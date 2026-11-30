"""
Step 5: Enrich MIMIC-IV v3.1 Eligible Cohort (N=1,520) with:
  1. Structured Code Status at T0 & during ICU stay (chartevents itemids 223758, 228687, 229784):
     Full Code vs DNR / DNI / Comfort Measures Only (CMO) at T0, AND post-T0 transition to DNR/CMO!
  2. Systemic Antineoplastic Therapy from prescriptions.csv.gz (cytotoxic chemotherapy, immune checkpoint
     inhibitors [ICI], targeted tyrosine kinase / monoclonal antibodies, high-dose steroids / hematologic induction).
  3. Structured Clinical Note Phenotyping from mimic-iv-note/2.2/note/discharge.csv.gz (1.09 GB)
     for our 1,520 patients:
       - Active malignancy confirmation vs remote/history-only cancer ("history of ... in remission / cured")
       - Recent/active systemic cancer therapy (chemo / immunotherapy / radiation / SCT / CAR-T)
       - Goals-of-care / palliative / hospice / comfort measures / withdrawal of life-sustaining therapy (WLST)
       - Tumor lysis syndrome (TLS) / obstructive uropathy / nephrotoxic drug (cisplatin/methotrexate/ICI/vancomycin)
  Saves outputs/mimic_enriched.parquet + summary audit JSON.
"""
import json
import re
import time
import duckdb
import pandas as pd
import numpy as np

import config

MIMIC = config.MIMIC_IV_DIR.as_posix()
NOTE_PATH = config.MIMIC_IV_NOTE_PATH.as_posix()

# Comprehensive antineoplastic drug patterns (prescriptions)
CHEMO_REGEX = (
    r"(cisplatin|carboplatin|oxaliplatin|cyclophosphamide|ifosfamide|melphalan|bendamustine|"
    r"doxorubicin|daunorubicin|epirubicin|idarubicin|mitoxantrone|bleomycin|"
    r"paclitaxel|docetaxel|vincristine|vinblastine|vinorelbine|etoposide|irinotecan|topotecan|"
    r"fluorouracil|capecitabine|gemcitabine|cytarabine|methotrexate|pemetrexed|fludarabine|"
    r"azacitidine|decitabine|hydroxyurea|temozolomide|busulfan|thiotepa|bortezomib|carfilzomib|"
    r"lenalidomide|pomalidomide|thalidomide|venetoclax)"
)
ICI_TARGETED_REGEX = (
    r"(pembrolizumab|nivolumab|ipilimumab|atezolizumab|durvalumab|avelumab|cemiplimab|"
    r"rituximab|obinutuzumab|daratumumab|brentuximab|blinatumomab|trastuzumab|bevacizumab|"
    r"cetuximab|panitumumab|imatinib|dasatinib|nilotinib|ibrutinib|acalabrutinib|ruxolitinib|"
    r"osimertinib|erlotinib|gefitinib|crizotinib|alectinib|sunitinib|sorafenib|pazopanib|"
    r"cabozantinib|lenvatinib|palbociclib|ribociclib|olaparib|midostaurin|gilteritinib)"
)

# Clinical Note NLP regex extractors (strictly anchored to avoid negated mentions!)
RE_ACTIVE_TX = re.compile(
    r"(?<!no )(?<!without )(?<!never )(chemotherapy|chemo\b|immunotherapy|pembrolizumab|nivolumab|ipilimumab|"
    r"atezolizumab|rituximab|car-?t|stem cell transplant|bmt\b|hsct\b|bone marrow transplant|"
    r"radiation therapy|radiotherapy|targeted therapy|cycle \d|s/p .{0,25}chemo|receiving .{0,25}chemo|"
    r"induction therapy|consolidation therapy|tyrosine kinase)",
    re.I,
)
RE_ACTIVE_MALIG = re.compile(
    r"(metastatic|stage\s*(iii|iv|3|4)\b|widely metastatic|progressive disease|relapsed|refractory|"
    r"newly diagnosed .{0,30}(cancer|carcinoma|leukemia|lymphoma|myeloma|sarcoma|melanoma)|"
    r"active .{0,20}(malignancy|cancer|leukemia|lymphoma|myeloma)|blast crisis|acute myeloid|acute lymphoblastic|"
    r"diffuse large b|multiple myeloma|hepatocellular carcinoma|pancreatic adenocarcinoma|glioblastoma|"
    r"small cell lung|non-?small cell|cholangiocarcinoma|oncology consult|heme/onc|hematology/oncology)",
    re.I,
)
RE_HISTORY_ONLY = re.compile(
    r"(history of .{0,35}(cancer|carcinoma|lymphoma|leukemia|melanoma|sarcoma).{0,40}(remission|cured|no evidence of disease|ned\b|years ago|resected in 19|resected in 20\d\d))",
    re.I,
)
RE_CMO_WLST = re.compile(
    r"(comfort measures only|\bcmo\b|comfort-focused|palliative extubation|withdrawal of life|"
    r"withdrawn from life|transitioned to comfort|hospice|made dnr/dni|goals of care.{0,50}(comfort|palliative|hospice|withdraw))",
    re.I,
)
RE_TLS = re.compile(r"(tumor lysis syndrome|\btls\b|rasburicase)", re.I)
RE_OBSTRUCTIVE = re.compile(r"(obstructive uropathy|hydronephrosis|ureteral obstruction|nephrostomy|foley obstruction|post-?renal)", re.I)
RE_NEPHROTOXIN = re.compile(r"(cisplatin|methotrexate|amphotericin|aminoglycoside|vancomycin|tacrolimus|cyclosporine|contrast-?induced|checkpoint inhibitor.{0,30}(nephritis|aki))", re.I)


def main():
    t0 = time.time()
    df_base = pd.read_parquet(config.OUTPUT_DIR / "cohort_baseline.parquet")
    print(f"Enriching MIMIC-IV cohort (N={len(df_base):,}) with Code Status, Oncology Meds, and Discharge Notes...")

    con = duckdb.connect()
    con.execute("SET memory_limit='8GB'; SET threads=4;")
    con.register("cohort_df", df_base[["subject_id", "hadm_id", "stay_id", "hours_icu_to_t0"]])

    # Re-fetch exact t0 timestamp by linking icustays.intime + hours_icu_to_t0
    con.execute(f"""
        CREATE TEMP TABLE cohort_t0 AS
        SELECT
            c.subject_id, c.hadm_id, c.stay_id,
            CAST(i.intime AS TIMESTAMP) AS intime,
            CAST(i.outtime AS TIMESTAMP) AS outtime,
            CAST(i.intime AS TIMESTAMP) + CAST(ROUND(c.hours_icu_to_t0 * 60) AS BIGINT) * INTERVAL '1 minute' AS t0
        FROM cohort_df c
        INNER JOIN read_csv_auto('{MIMIC}/icu/icustays.csv.gz') i ON c.stay_id = i.stay_id
    """)

    # 1. Structured Code Status from chartevents (223758, 228687, 229784)
    print("  [1/3] Extracting structured Code Status (Full Code vs DNR/DNI/CMO) from chartevents...")
    df_code = con.execute(f"""
        WITH cs AS (
            SELECT
                c.stay_id,
                c.t0,
                CAST(ch.charttime AS TIMESTAMP) AS charttime,
                LOWER(COALESCE(CAST(ch.value AS VARCHAR), '')) AS val
            FROM read_csv_auto('{MIMIC}/icu/chartevents.csv.gz') ch
            INNER JOIN cohort_t0 c ON ch.stay_id = c.stay_id
            WHERE ch.itemid IN (223758, 228687, 229784)
              AND ch.value IS NOT NULL
        ),
        classified AS (
            SELECT
                stay_id, t0, charttime, val,
                CASE
                    WHEN val LIKE '%comfort%' OR val LIKE '%cmo%' THEN 'CMO'
                    WHEN val LIKE '%dnr%' OR val LIKE '%dni%' OR val LIKE '%do not%' THEN 'DNR_DNI'
                    WHEN val LIKE '%full%' THEN 'FULL_CODE'
                    ELSE 'OTHER'
                END AS cs_cat
            FROM cs
        )
        SELECT
            c.stay_id,
            -- Latest code status on or before T0 (or within 2h after T0 if first charted then)
            ARG_MAX(cl.cs_cat, cl.charttime) FILTER (WHERE cl.charttime <= c.t0 + INTERVAL '2 hours') AS code_status_t0,
            -- Any limitation (DNR/DNI/CMO) at or before T0
            MAX(CASE WHEN cl.charttime <= c.t0 + INTERVAL '2 hours' AND cl.cs_cat IN ('DNR_DNI', 'CMO') THEN 1 ELSE 0 END) AS any_limit_at_t0,
            MAX(CASE WHEN cl.charttime <= c.t0 + INTERVAL '2 hours' AND cl.cs_cat = 'CMO' THEN 1 ELSE 0 END) AS cmo_at_t0,
            -- Any limitation EVER during ICU stay (captures post-T0 transition to DNR/CMO/WLST)
            MAX(CASE WHEN cl.cs_cat IN ('DNR_DNI', 'CMO') THEN 1 ELSE 0 END) AS any_limit_ever_icu,
            MAX(CASE WHEN cl.cs_cat = 'CMO' THEN 1 ELSE 0 END) AS cmo_ever_icu,
            MIN(DATE_DIFF('minute', c.t0, cl.charttime) / 60.0) FILTER (WHERE cl.charttime > c.t0 AND cl.cs_cat = 'CMO') AS hours_t0_to_cmo
        FROM cohort_t0 c
        LEFT JOIN classified cl ON c.stay_id = cl.stay_id
        GROUP BY c.stay_id
    """).df()

    # 2. Systemic Antineoplastic Medications from prescriptions.csv.gz (index + prior 90d admissions)
    print("  [2/3] Extracting systemic antineoplastic therapy (chemo / ICI / targeted) from prescriptions...")
    df_rx = con.execute(f"""
        SELECT
            c.stay_id,
            MAX(CASE WHEN regexp_matches(LOWER(COALESCE(p.drug, '')), '{CHEMO_REGEX}') THEN 1 ELSE 0 END) AS rx_chemo_90d,
            MAX(CASE WHEN regexp_matches(LOWER(COALESCE(p.drug, '')), '{ICI_TARGETED_REGEX}') THEN 1 ELSE 0 END) AS rx_ici_targeted_90d
        FROM cohort_t0 c
        LEFT JOIN read_csv_auto('{MIMIC}/hosp/prescriptions.csv.gz') p
            ON c.subject_id = p.subject_id
           AND CAST(p.starttime AS TIMESTAMP) BETWEEN c.t0 - INTERVAL '90 days' AND c.outtime
        GROUP BY c.stay_id
    """).df()

    # 3. Clinical Note Phenotyping from mimic-iv-note/2.2/note/discharge.csv.gz
    print("  [3/3] Extracting active cancer, therapy, GOC/WLST, TLS & AKI etiology from MIMIC-IV-Note...")
    df_notes = con.execute(f"""
        SELECT c.stay_id, n.text
        FROM cohort_t0 c
        LEFT JOIN read_csv_auto('{NOTE_PATH}') n ON c.hadm_id = n.hadm_id
    """).df()

    note_feats = []
    for stay_id, grp in df_notes.groupby("stay_id"):
        texts = [str(t) for t in grp["text"].dropna().tolist()]
        full_txt = "\n".join(texts)
        has_note = int(len(full_txt) > 50)
        act_tx = int(bool(RE_ACTIVE_TX.search(full_txt))) if has_note else 0
        act_mal = int(bool(RE_ACTIVE_MALIG.search(full_txt))) if has_note else 0
        hist_only_hit = int(bool(RE_HISTORY_ONLY.search(full_txt))) if has_note else 0
        cmo_wlst = int(bool(RE_CMO_WLST.search(full_txt))) if has_note else 0
        tls = int(bool(RE_TLS.search(full_txt))) if has_note else 0
        obstruct = int(bool(RE_OBSTRUCTIVE.search(full_txt))) if has_note else 0
        nephro = int(bool(RE_NEPHROTOXIN.search(full_txt))) if has_note else 0
        note_feats.append({
            "stay_id": stay_id,
            "has_discharge_note": has_note,
            "note_active_onco_tx": act_tx,
            "note_active_malignancy": act_mal,
            "note_history_remission_flag": hist_only_hit,
            "note_cmo_or_wlst": cmo_wlst,
            "note_tls": tls,
            "note_obstructive_aki": obstruct,
            "note_nephrotoxin": nephro,
        })
    df_note_feat = pd.DataFrame(note_feats)

    df_enriched = (
        df_base
        .merge(df_code, on="stay_id", how="left")
        .merge(df_rx, on="stay_id", how="left")
        .merge(df_note_feat, on="stay_id", how="left")
    )

    # Composite clinical flags for sensitivity analyses
    df_enriched["full_code_at_t0"] = (df_enriched["any_limit_at_t0"].fillna(0) == 0).astype(int)
    df_enriched["active_cancer_confirmed"] = (
        (df_enriched["has_heme_cancer"] == 1)
        | (df_enriched["has_metastatic_cancer"] == 1)
        | (df_enriched["rx_chemo_90d"].fillna(0) == 1)
        | (df_enriched["rx_ici_targeted_90d"].fillna(0) == 1)
        | (df_enriched["note_active_onco_tx"].fillna(0) == 1)
        | (df_enriched["note_active_malignancy"].fillna(0) == 1)
        | (df_enriched["note_history_remission_flag"].fillna(0) == 0)
    ).astype(int)
    df_enriched["strict_active_cancer_or_tx"] = (
        (df_enriched["has_metastatic_cancer"] == 1)
        | (df_enriched["rx_chemo_90d"].fillna(0) == 1)
        | (df_enriched["rx_ici_targeted_90d"].fillna(0) == 1)
        | (df_enriched["note_active_onco_tx"].fillna(0) == 1)
        | (df_enriched["note_active_malignancy"].fillna(0) == 1)
    ).astype(int)

    out_path = config.OUTPUT_DIR / "mimic_enriched.parquet"
    df_enriched.to_parquet(out_path, index=False)

    summary = {
        "n_total": int(len(df_enriched)),
        "has_code_status_t0_pct": float(df_enriched["code_status_t0"].notna().mean()),
        "full_code_at_t0_n": int(df_enriched["full_code_at_t0"].sum()),
        "any_limit_at_t0_n": int(df_enriched["any_limit_at_t0"].fillna(0).sum()),
        "cmo_at_t0_n": int(df_enriched["cmo_at_t0"].fillna(0).sum()),
        "cmo_ever_icu_n": int(df_enriched["cmo_ever_icu"].fillna(0).sum()),
        "rx_chemo_90d_n": int(df_enriched["rx_chemo_90d"].fillna(0).sum()),
        "rx_ici_targeted_90d_n": int(df_enriched["rx_ici_targeted_90d"].fillna(0).sum()),
        "has_discharge_note_n": int(df_enriched["has_discharge_note"].fillna(0).sum()),
        "note_active_onco_tx_n": int(df_enriched["note_active_onco_tx"].fillna(0).sum()),
        "note_active_malignancy_n": int(df_enriched["note_active_malignancy"].fillna(0).sum()),
        "strict_active_cancer_or_tx_n": int(df_enriched["strict_active_cancer_or_tx"].sum()),
        "note_cmo_or_wlst_n": int(df_enriched["note_cmo_or_wlst"].fillna(0).sum()),
        "note_tls_n": int(df_enriched["note_tls"].fillna(0).sum()),
        "note_obstructive_aki_n": int(df_enriched["note_obstructive_aki"].fillna(0).sum()),
        "by_subtype_limit_at_t0": df_enriched.groupby("cancer_subtype")["any_limit_at_t0"].mean().to_dict(),
        "by_subtype_cmo_ever": df_enriched.groupby("cancer_subtype")["cmo_ever_icu"].mean().to_dict(),
        "by_subtype_strict_active": df_enriched.groupby("cancer_subtype")["strict_active_cancer_or_tx"].mean().to_dict(),
    }
    with open(config.OUTPUT_DIR / "mimic_enrichment_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nDONE in {(time.time() - t0)/60.0:.1f} min! Summary:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
