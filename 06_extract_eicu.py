"""
Step 6: Harmonized DuckDB Extractor for eICU-CRD 2.0 (192 US Hospitals)
Applies the EXACT same Target Trial Protocol as MIMIC-IV v3.1:
  - Adult malignancy ICU patients (hematologic > metastatic_solid > non_metastatic_solid)
  - Exclude ESKD / chronic maintenance dialysis / kidney transplant
  - Strict KDIGO Stage 3 AKI (pre-ICU/admit baseline SCr + race-free 2021 CKD-EPI fallback + strict continuous UO)
  - First qualifying Stage 3 AKI stay per unique patient (uniquepid)
  - Exclude prior RRT/death at T0 and immediate urgent T0 indications (K+>6.0, pH<7.15, HCO3-<12.0)
  - Extracts structured Code Status / Care Limitation at T0 (Full therapy vs DNR/CMO from carePlanGeneral!)
  - Extracts 22 harmonized baseline covariates, 6h time-varying panel [0, 48h], RRT timing/modality (CRRT vs IHD),
    hospital ID / teaching status / region, 28-day in-hospital mortality, hospital mortality, ICU mortality, MAKE30.
"""
import json
import time
import duckdb
import pandas as pd

import config

EICU = config.EICU_DIR.as_posix()


def csv_eicu(name: str) -> str:
    return f"read_csv_auto('{EICU}/{name}.csv.gz', quote='\"', escape='\"', strict_mode=false)"


def main():
    t0_wall = time.time()
    db_path = config.OUTPUT_DIR / "work_eicu_tte.duckdb"
    if db_path.exists():
        db_path.unlink()

    con = duckdb.connect(str(db_path))
    con.execute("SET memory_limit='8GB'; SET threads=4; SET preserve_insertion_order=false;")

    print("\n[eICU 1/6] Identifying adult malignancy ICU stays & comorbidities across US hospitals...")
    con.execute(f"""
        CREATE TABLE eicu_dx AS
        SELECT
            patientunitstayid,
            MAX(CASE WHEN lower(diagnosisstring) LIKE '%leukemia%' OR lower(diagnosisstring) LIKE '%lymphoma%'
                       OR lower(diagnosisstring) LIKE '%myeloma%' OR lower(diagnosisstring) LIKE '%hematologic malign%'
                       OR regexp_matches(UPPER(COALESCE(icd9code,'')), '(^|,\\s*)(20[0-8]|C8[1-9]|C9[0-6])')
                     THEN 1 ELSE 0 END) AS dx_heme,
            MAX(CASE WHEN lower(diagnosisstring) LIKE '%metastas%' OR lower(diagnosisstring) LIKE '%metastatic%'
                       OR regexp_matches(UPPER(COALESCE(icd9code,'')), '(^|,\\s*)(19[6-9]|C7[7-9]|C80)')
                     THEN 1 ELSE 0 END) AS dx_met,
            MAX(CASE WHEN (lower(diagnosisstring) LIKE '%oncology%' OR lower(diagnosisstring) LIKE '%cancer%'
                       OR lower(diagnosisstring) LIKE '%carcinoma%' OR lower(diagnosisstring) LIKE '%sarcoma%'
                       OR lower(diagnosisstring) LIKE '%malignan%' OR lower(diagnosisstring) LIKE '%melanoma%'
                       OR regexp_matches(UPPER(COALESCE(icd9code,'')), '(^|,\\s*)(1[4-6][0-9]|17[0-2]|17[4-9]|18[0-9]|19[0-5]|C[0-6][0-9]|C7[0-6])'))
                      AND lower(diagnosisstring) NOT LIKE '%benign%'
                      AND lower(diagnosisstring) NOT LIKE '%basal cell%'
                      AND lower(diagnosisstring) NOT LIKE '%squamous cell skin%'
                     THEN 1 ELSE 0 END) AS dx_solid,
            MAX(CASE WHEN lower(diagnosisstring) LIKE '%end stage renal%' OR lower(diagnosisstring) LIKE '%esrd%'
                       OR lower(diagnosisstring) LIKE '%dialysis dependent%' OR lower(diagnosisstring) LIKE '%chronic dialysis%'
                       OR regexp_matches(UPPER(COALESCE(icd9code,'')), '(^|,\\s*)(585\\.6|N18\\.6|V45\\.1|Z99\\.2)')
                     THEN 1 ELSE 0 END) AS dx_eskd,
            MAX(CASE WHEN lower(diagnosisstring) LIKE '%renal transplant%' OR lower(diagnosisstring) LIKE '%kidney transplant%'
                       OR regexp_matches(UPPER(COALESCE(icd9code,'')), '(^|,\\s*)(V42\\.0|Z94\\.0)')
                     THEN 1 ELSE 0 END) AS dx_ktx,
            MAX(CASE WHEN lower(diagnosisstring) LIKE '%chronic kidney%' OR lower(diagnosisstring) LIKE '%chronic renal%'
                       OR regexp_matches(UPPER(COALESCE(icd9code,'')), '(^|,\\s*)(585|N18)')
                     THEN 1 ELSE 0 END) AS dx_ckd,
            MAX(CASE WHEN lower(diagnosisstring) LIKE '%cirrhosis%' OR lower(diagnosisstring) LIKE '%hepatic failure%'
                       OR lower(diagnosisstring) LIKE '%liver failure%'
                     THEN 1 ELSE 0 END) AS dx_liver,
            MAX(CASE WHEN lower(diagnosisstring) LIKE '%sepsis%' OR lower(diagnosisstring) LIKE '%septic%'
                     THEN 1 ELSE 0 END) AS dx_sepsis
        FROM {csv_eicu('diagnosis')}
        GROUP BY patientunitstayid
    """)

    con.execute(f"""
        CREATE TABLE eicu_phx AS
        SELECT
            patientunitstayid,
            MAX(CASE WHEN lower(pasthistorypath) LIKE '%leukemia%' OR lower(pasthistorypath) LIKE '%lymphoma%'
                       OR lower(pasthistorypath) LIKE '%myeloma%' THEN 1 ELSE 0 END) AS phx_heme,
            MAX(CASE WHEN lower(pasthistorypath) LIKE '%metastas%' THEN 1 ELSE 0 END) AS phx_met,
            MAX(CASE WHEN lower(pasthistorypath) LIKE '%oncology%' OR lower(pasthistorypath) LIKE '%cancer%' THEN 1 ELSE 0 END) AS phx_solid,
            MAX(CASE WHEN lower(pasthistorypath) LIKE '%chemotherapy%' OR lower(pasthistorypath) LIKE '%radiation%' THEN 1 ELSE 0 END) AS phx_onco_tx,
            MAX(CASE WHEN lower(pasthistorypath) LIKE '%renal failure%' AND (lower(pasthistorypath) LIKE '%dialysis%' OR lower(pasthistorypath) LIKE '%end stage%')
                     THEN 1 ELSE 0 END) AS phx_eskd,
            MAX(CASE WHEN lower(pasthistorypath) LIKE '%renal transplant%' THEN 1 ELSE 0 END) AS phx_ktx,
            MAX(CASE WHEN lower(pasthistorypath) LIKE '%renal insufficiency%' OR lower(pasthistorypath) LIKE '%chronic renal%'
                     THEN 1 ELSE 0 END) AS phx_ckd,
            MAX(CASE WHEN lower(pasthistorypath) LIKE '%cirrhosis%' OR lower(pasthistorypath) LIKE '%hepatic failure%'
                     THEN 1 ELSE 0 END) AS phx_liver
        FROM {csv_eicu('pastHistory')}
        GROUP BY patientunitstayid
    """)

    con.execute(f"""
        CREATE TABLE eicu_ap AS
        SELECT
            patientunitstayid,
            MAX(CASE WHEN leukemia = 1 OR lymphoma = 1 THEN 1 ELSE 0 END) AS ap_heme,
            MAX(CASE WHEN metastaticcancer = 1 THEN 1 ELSE 0 END) AS ap_met,
            MAX(CASE WHEN cirrhosis = 1 OR hepaticfailure = 1 THEN 1 ELSE 0 END) AS ap_liver,
            MAX(CASE WHEN diabetes = 1 THEN 1 ELSE 0 END) AS diabetes,
            MAX(CASE WHEN oobintubday1 = 1 OR ventday1 = 1 THEN 1 ELSE 0 END) AS ap_vent_d1
        FROM {csv_eicu('apachePredVar')}
        GROUP BY patientunitstayid
    """)

    con.execute(f"""
        CREATE TABLE eicu_chronic_tx AS
        SELECT DISTINCT patientunitstayid, 1 AS tx_chronic_dialysis
        FROM {csv_eicu('treatment')}
        WHERE lower(treatmentstring) LIKE '%for chronic renal failure%'
    """)

    con.execute(f"""
        CREATE TABLE all_cancer_eicu AS
        SELECT
            p.uniquepid,
            p.patienthealthsystemstayid,
            p.patientunitstayid AS stay_id,
            p.hospitalid,
            h.teachingstatus,
            h.region,
            h.numbedscategory,
            CASE WHEN p.gender = 'Male' THEN 'M' WHEN p.gender = 'Female' THEN 'F' ELSE 'U' END AS gender,
            CASE
                WHEN TRIM(CAST(p.age AS VARCHAR)) = '> 89' THEN 90.0
                ELSE TRY_CAST(p.age AS DOUBLE)
            END AS age,
            COALESCE(
                CASE WHEN p.admissionweight BETWEEN 30 AND 250 THEN p.admissionweight END,
                CASE WHEN p.dischargeweight BETWEEN 30 AND 250 THEN p.dischargeweight END,
                CASE WHEN p.gender = 'Male' THEN 80.0 ELSE 68.0 END
            ) AS weight_kg,
            p.unitdischargeoffset,
            p.hospitaldischargeoffset,
            CASE WHEN p.unitdischargestatus = 'Expired' THEN 1 ELSE 0 END AS icu_expire_flag,
            CASE WHEN p.hospitaldischargestatus = 'Expired' THEN 1 ELSE 0 END AS hospital_expire_flag,
            CASE
                WHEN p.hospitaldischargestatus = 'Expired' AND p.hospitaldischargeoffset IS NOT NULL THEN p.hospitaldischargeoffset
                WHEN p.unitdischargestatus = 'Expired' AND p.unitdischargeoffset IS NOT NULL THEN p.unitdischargeoffset
                ELSE NULL
            END AS death_offset_min,
            GREATEST(COALESCE(d.dx_heme,0), COALESCE(ph.phx_heme,0), COALESCE(a.ap_heme,0)) AS has_heme_cancer,
            GREATEST(COALESCE(d.dx_met,0), COALESCE(ph.phx_met,0), COALESCE(a.ap_met,0)) AS has_metastatic_cancer,
            GREATEST(COALESCE(d.dx_solid,0), COALESCE(ph.phx_solid,0)) AS has_solid_cancer,
            GREATEST(COALESCE(d.dx_eskd,0), COALESCE(ph.phx_eskd,0), COALESCE(ct.tx_chronic_dialysis,0)) AS has_eskd,
            GREATEST(COALESCE(d.dx_ktx,0), COALESCE(ph.phx_ktx,0)) AS has_ktx,
            GREATEST(COALESCE(d.dx_ckd,0), COALESCE(ph.phx_ckd,0)) AS ckd,
            GREATEST(COALESCE(d.dx_liver,0), COALESCE(ph.phx_liver,0), COALESCE(a.ap_liver,0)) AS liver_disease,
            COALESCE(d.dx_sepsis, 0) AS sepsis_icd,
            COALESCE(a.diabetes, 0) AS diabetes,
            COALESCE(a.ap_vent_d1, 0) AS ap_vent_d1
        FROM {csv_eicu('patient')} p
        LEFT JOIN {csv_eicu('hospital')} h ON p.hospitalid = h.hospitalid
        LEFT JOIN eicu_dx d ON p.patientunitstayid = d.patientunitstayid
        LEFT JOIN eicu_phx ph ON p.patientunitstayid = ph.patientunitstayid
        LEFT JOIN eicu_ap a ON p.patientunitstayid = a.patientunitstayid
        LEFT JOIN eicu_chronic_tx ct ON p.patientunitstayid = ct.patientunitstayid
        WHERE (
            GREATEST(COALESCE(d.dx_heme,0), COALESCE(ph.phx_heme,0), COALESCE(a.ap_heme,0)) = 1
            OR GREATEST(COALESCE(d.dx_met,0), COALESCE(ph.phx_met,0), COALESCE(a.ap_met,0)) = 1
            OR GREATEST(COALESCE(d.dx_solid,0), COALESCE(ph.phx_solid,0)) = 1
        )
    """)

    con.execute("""
        CREATE TABLE eligible_base AS
        SELECT
            *,
            CASE
                WHEN has_heme_cancer = 1 THEN 'hematologic'
                WHEN has_metastatic_cancer = 1 THEN 'metastatic_solid'
                ELSE 'non_metastatic_solid'
            END AS cancer_subtype,
            CASE
                WHEN gender = 'F' THEN 0.7 * POWER(75.0 / (142.0 * POWER(0.9938, age) * 1.012), -1.0 / 1.2)
                ELSE 0.9 * POWER(75.0 / (142.0 * POWER(0.9938, age)), -1.0 / 1.2)
            END AS ckdepi75_scr
        FROM all_cancer_eicu
        WHERE age >= 18 AND has_eskd = 0 AND has_ktx = 0 AND unitdischargeoffset > 0
    """)

    n_cancer_pts = con.execute("SELECT COUNT(DISTINCT uniquepid) FROM all_cancer_eicu WHERE age >= 18").fetchone()[0]
    n_cancer_stays = con.execute("SELECT COUNT(*) FROM all_cancer_eicu WHERE age >= 18").fetchone()[0]
    n_hosp = con.execute("SELECT COUNT(DISTINCT hospitalid) FROM eligible_base").fetchone()[0]
    n_at_risk_pts = con.execute("SELECT COUNT(DISTINCT uniquepid) FROM eligible_base").fetchone()[0]
    print(f"  eICU adult cancer patients: {n_cancer_pts:,} ({n_cancer_stays:,} stays) -> excl. ESKD/Tx: {n_at_risk_pts:,} pts across {n_hosp} US hospitals")

    # ==========================================================================
    # STEP 2: Stream Labs, UO, RRT, Vasopressors, IMV, MAP, and Care Limitation
    # ==========================================================================
    print("\n[eICU 2/6] Streaming lab.csv.gz for cancer cohort...")
    con.execute(f"""
        CREATE TABLE cohort_labs AS
        SELECT
            l.patientunitstayid AS stay_id,
            l.labresultoffset AS offset_min,
            CASE
                WHEN lower(l.labname) = 'creatinine' THEN 'scr'
                WHEN lower(l.labname) = 'potassium' THEN 'k'
                WHEN lower(l.labname) IN ('bicarbonate', 'hco3') THEN 'hco3'
                WHEN lower(l.labname) = 'ph' THEN 'ph'
                WHEN lower(l.labname) = 'lactate' THEN 'lactate'
                WHEN lower(l.labname) = 'bun' THEN 'bun'
                WHEN lower(l.labname) = 'platelets x 1000' THEN 'platelets'
                WHEN lower(l.labname) = 'total bilirubin' THEN 'bilirubin'
                WHEN lower(l.labname) = 'albumin' THEN 'albumin'
                WHEN lower(l.labname) = 'wbc x 1000' THEN 'wbc'
                WHEN lower(l.labname) = 'hgb' THEN 'hb'
                WHEN lower(l.labname) = 'sodium' THEN 'sodium'
            END AS lab_name,
            l.labresult AS val
        FROM {csv_eicu('lab')} l
        INNER JOIN (SELECT stay_id FROM eligible_base) b ON l.patientunitstayid = b.stay_id
        WHERE l.labresult IS NOT NULL
          AND lower(l.labname) IN (
              'creatinine', 'potassium', 'bicarbonate', 'hco3', 'ph', 'lactate',
              'bun', 'platelets x 1000', 'total bilirubin', 'albumin', 'wbc x 1000', 'hgb', 'sodium'
          )
    """)

    print("\n[eICU 3/6] Streaming intakeOutput, treatment (RRT/IMV), infusionDrug (vaso), carePlanGeneral (Code Status)...")
    con.execute(f"""
        CREATE TABLE cohort_uo AS
        SELECT
            io.patientunitstayid AS stay_id,
            io.intakeoutputoffset AS offset_min,
            SUM(io.cellvaluenumeric) AS uo_ml
        FROM {csv_eicu('intakeOutput')} io
        INNER JOIN (SELECT stay_id, unitdischargeoffset FROM eligible_base) b ON io.patientunitstayid = b.stay_id
        WHERE lower(io.cellpath) LIKE '%output%'
          AND (lower(io.celllabel) LIKE '%urine%' OR lower(io.celllabel) LIKE '%foley%' OR lower(io.celllabel) LIKE '%void%')
          AND lower(io.celllabel) NOT LIKE '%stool%'
          AND io.cellvaluenumeric IS NOT NULL AND io.cellvaluenumeric >= 0 AND io.cellvaluenumeric <= 5000
          AND io.intakeoutputoffset BETWEEN 0 AND b.unitdischargeoffset
        GROUP BY io.patientunitstayid, io.intakeoutputoffset
    """)

    # RRT events from treatment.csv.gz (strictly excluding catheter placement & chronic dialysis)
    con.execute(f"""
        CREATE TABLE rrt_summary AS
        WITH raw_rrt AS (
            SELECT
                t.patientunitstayid AS stay_id,
                t.treatmentoffset AS rrt_offset_min,
                CASE
                    WHEN lower(t.treatmentstring) LIKE '%c v v h%' OR lower(t.treatmentstring) LIKE '%crrt%'
                      OR lower(t.treatmentstring) LIKE '%ultrafiltr%' THEN 'CRRT'
                    WHEN lower(t.treatmentstring) LIKE '%peritoneal%' THEN 'PD'
                    ELSE 'IHD'
                END AS modality
            FROM {csv_eicu('treatment')} t
            INNER JOIN (SELECT stay_id FROM eligible_base) b ON t.patientunitstayid = b.stay_id
            WHERE (
                lower(t.treatmentstring) LIKE '%c v v h%'
                OR lower(t.treatmentstring) LIKE '%crrt%'
                OR lower(t.treatmentstring) LIKE '%hemodialysis%'
                OR lower(t.treatmentstring) LIKE '%ultrafiltration%'
                OR lower(t.treatmentstring) LIKE '%treatment of hyperkalemia|dialysis%'
            )
            AND lower(t.treatmentstring) NOT LIKE '%catheter%'
            AND lower(t.treatmentstring) NOT LIKE '%shunt%'
            AND lower(t.treatmentstring) NOT LIKE '%access surgery%'
            AND lower(t.treatmentstring) NOT LIKE '%chronic%'
        ),
        ord AS (
            SELECT *, ROW_NUMBER() OVER (PARTITION BY stay_id ORDER BY rrt_offset_min) AS rn
            FROM raw_rrt
        )
        SELECT
            stay_id,
            MIN(rrt_offset_min) AS first_rrt_min,
            MAX(rrt_offset_min) AS last_rrt_min,
            MAX(CASE WHEN rn = 1 THEN modality END) AS first_rrt_modality,
            MAX(CASE WHEN modality = 'CRRT' THEN 1 ELSE 0 END) AS ever_crrt,
            MAX(CASE WHEN modality = 'IHD' THEN 1 ELSE 0 END) AS ever_ihd
        FROM ord
        GROUP BY stay_id
    """)

    # Vasopressors & IMV
    con.execute(f"""
        CREATE TABLE cohort_vaso AS
        SELECT
            inf.patientunitstayid AS stay_id,
            inf.infusionoffset AS offset_min
        FROM {csv_eicu('infusionDrug')} inf
        INNER JOIN (SELECT stay_id FROM eligible_base) b ON inf.patientunitstayid = b.stay_id
        WHERE lower(inf.drugname) LIKE '%norepi%' OR lower(inf.drugname) LIKE '%levophed%'
           OR lower(inf.drugname) LIKE '%vasopressin%' OR lower(inf.drugname) LIKE '%phenyleph%'
           OR lower(inf.drugname) LIKE '%neosyneph%' OR lower(inf.drugname) LIKE '%dopamine%'
           OR (lower(inf.drugname) LIKE '%epinephrine%' AND lower(inf.drugname) NOT LIKE '%lidocaine%')
    """)

    con.execute(f"""
        CREATE TABLE cohort_imv AS
        SELECT
            t.patientunitstayid AS stay_id,
            t.treatmentoffset AS offset_min
        FROM {csv_eicu('treatment')} t
        INNER JOIN (SELECT stay_id FROM eligible_base) b ON t.patientunitstayid = b.stay_id
        WHERE lower(t.treatmentstring) LIKE '%mechanical ventilation%'
           OR lower(t.treatmentstring) LIKE '%endotracheal%'
    """)

    con.execute(f"""
        CREATE TABLE cohort_code AS
        SELECT
            cp.patientunitstayid AS stay_id,
            cp.cplitemoffset AS offset_min,
            CASE
                WHEN lower(cp.cplitemvalue) LIKE '%comfort%' THEN 'CMO'
                WHEN lower(cp.cplitemvalue) LIKE '%do not%' OR lower(cp.cplitemvalue) LIKE '%no cpr%'
                  OR lower(cp.cplitemvalue) LIKE '%no intubation%' OR lower(cp.cplitemvalue) LIKE '%no augmentation%'
                  OR lower(cp.cplitemvalue) LIKE '%no vasopressor%' THEN 'DNR_DNI'
                WHEN lower(cp.cplitemvalue) LIKE '%full%' THEN 'FULL_CODE'
                ELSE 'OTHER'
            END AS cs_cat
        FROM {csv_eicu('carePlanGeneral')} cp
        INNER JOIN (SELECT stay_id FROM eligible_base) b ON cp.patientunitstayid = b.stay_id
        WHERE cp.cplgroup = 'Care Limitation'
    """)

    print("\n[eICU 4/6] Streaming vitalPeriodic.csv.gz for MAP...")
    con.execute(f"""
        CREATE TABLE cohort_map AS
        SELECT
            v.patientunitstayid AS stay_id,
            v.observationoffset AS offset_min,
            COALESCE(v.systemicmean, (v.systemicsystolic + 2.0 * v.systemicdiastolic) / 3.0) AS map_val
        FROM {csv_eicu('vitalPeriodic')} v
        INNER JOIN (SELECT stay_id FROM eligible_base) b ON v.patientunitstayid = b.stay_id
        WHERE COALESCE(v.systemicmean, (v.systemicsystolic + 2.0 * v.systemicdiastolic) / 3.0) BETWEEN 20 AND 200
    """)

    # ==========================================================================
    # STEP 3: Compute KDIGO Stage 3 AKI T0 (SCr + Strict Continuous UO)
    # ==========================================================================
    print("\n[eICU 5/6] Computing KDIGO Stage 3 Time Zero (T0) & exclusions...")
    con.execute("""
        CREATE TABLE kdigo3_scr AS
        WITH scr_all AS (
            SELECT l.stay_id, b.unitdischargeoffset, b.ckd, b.ckdepi75_scr, l.offset_min, l.val AS scr
            FROM cohort_labs l INNER JOIN eligible_base b ON l.stay_id = b.stay_id
            WHERE l.lab_name = 'scr' AND l.val BETWEEN 0.2 AND 25.0
        ),
        bl_raw AS (
            SELECT
                stay_id, MAX(ckd) AS ckd, MAX(ckdepi75_scr) AS ckdepi75_scr,
                MIN(scr) FILTER (WHERE offset_min < -360) AS pre_icu_scr,
                MIN(scr) FILTER (WHERE offset_min BETWEEN -360 AND 1440) AS admit_24h_scr
            FROM scr_all GROUP BY stay_id
        ),
        baseline AS (
            SELECT
                stay_id,
                CASE
                    WHEN pre_icu_scr IS NOT NULL THEN LEAST(pre_icu_scr, COALESCE(admit_24h_scr, pre_icu_scr))
                    WHEN ckd = 0 AND admit_24h_scr IS NOT NULL THEN LEAST(admit_24h_scr, ckdepi75_scr)
                    ELSE admit_24h_scr
                END AS baseline_scr,
                CASE
                    WHEN pre_icu_scr IS NOT NULL THEN 'measured_pre_icu'
                    WHEN ckd = 0 AND admit_24h_scr IS NOT NULL AND ckdepi75_scr < admit_24h_scr THEN 'ckdepi75_imputed'
                    ELSE 'measured_icu_admit'
                END AS baseline_scr_source
            FROM bl_raw
        ),
        scr_icu AS (
            SELECT
                s.stay_id, s.offset_min, s.scr, bl.baseline_scr, bl.baseline_scr_source,
                MIN(s.scr) OVER (PARTITION BY s.stay_id ORDER BY s.offset_min RANGE BETWEEN 2880 PRECEDING AND CURRENT ROW) AS min_48h,
                MIN(s.scr) OVER (PARTITION BY s.stay_id ORDER BY s.offset_min RANGE BETWEEN 10080 PRECEDING AND CURRENT ROW) AS min_7d
            FROM scr_all s INNER JOIN baseline bl ON s.stay_id = bl.stay_id
            WHERE s.offset_min BETWEEN 0 AND s.unitdischargeoffset AND bl.baseline_scr IS NOT NULL
        )
        SELECT
            stay_id,
            MIN(baseline_scr) AS baseline_scr,
            MAX(baseline_scr_source) AS baseline_scr_source,
            MIN(offset_min) FILTER (
                WHERE (scr >= 3.0 * LEAST(baseline_scr, min_7d))
                   OR (scr >= 4.0 AND (scr - min_48h >= 0.3 OR scr >= 1.5 * LEAST(baseline_scr, min_7d)))
            ) AS t0_scr_min
        FROM scr_icu GROUP BY stay_id
    """)

    con.execute("""
        CREATE TABLE kdigo3_uo AS
        WITH uo_tm AS (
            SELECT
                u.stay_id, u.offset_min, u.uo_ml, b.weight_kg,
                (u.offset_min - LAG(u.offset_min) OVER (PARTITION BY u.stay_id ORDER BY u.offset_min)) / 60.0 AS hrs_prev
            FROM cohort_uo u INNER JOIN eligible_base b ON u.stay_id = b.stay_id
        ),
        uo_win AS (
            SELECT
                stay_id, offset_min, weight_kg,
                SUM(uo_ml) OVER (PARTITION BY stay_id ORDER BY offset_min RANGE BETWEEN 720 PRECEDING AND CURRENT ROW) AS uo_12h,
                SUM(uo_ml) OVER (PARTITION BY stay_id ORDER BY offset_min RANGE BETWEEN 1440 PRECEDING AND CURRENT ROW) AS uo_24h,
                (offset_min - MIN(offset_min) OVER (PARTITION BY stay_id ORDER BY offset_min RANGE BETWEEN 720 PRECEDING AND CURRENT ROW)) / 60.0 AS span_12h,
                (offset_min - MIN(offset_min) OVER (PARTITION BY stay_id ORDER BY offset_min RANGE BETWEEN 1440 PRECEDING AND CURRENT ROW)) / 60.0 AS span_24h,
                MAX(hrs_prev) OVER (PARTITION BY stay_id ORDER BY offset_min RANGE BETWEEN 720 PRECEDING AND CURRENT ROW) AS maxgap_12h,
                MAX(hrs_prev) OVER (PARTITION BY stay_id ORDER BY offset_min RANGE BETWEEN 1440 PRECEDING AND CURRENT ROW) AS maxgap_24h,
                COUNT(*) OVER (PARTITION BY stay_id ORDER BY offset_min RANGE BETWEEN 720 PRECEDING AND CURRENT ROW) AS cnt_12h,
                COUNT(*) OVER (PARTITION BY stay_id ORDER BY offset_min RANGE BETWEEN 1440 PRECEDING AND CURRENT ROW) AS cnt_24h
            FROM uo_tm
        )
        SELECT
            stay_id,
            MIN(offset_min) FILTER (
                WHERE (
                    span_24h >= 22.0 AND cnt_24h >= 6 AND COALESCE(maxgap_24h, 99.0) <= 6.0
                    AND (uo_24h / (weight_kg * GREATEST(span_24h, 24.0))) < 0.3
                ) OR (
                    span_12h >= 11.0 AND cnt_12h >= 3 AND COALESCE(maxgap_12h, 99.0) <= 6.0
                    AND uo_12h = 0.0
                )
            ) AS t0_uo_min
        FROM uo_win GROUP BY stay_id
    """)

    con.execute("""
        CREATE TABLE stage3_candidates AS
        WITH raw_s3 AS (
            SELECT
                b.*, s.baseline_scr, s.baseline_scr_source, s.t0_scr_min, u.t0_uo_min,
                CASE
                    WHEN s.t0_scr_min IS NOT NULL AND u.t0_uo_min IS NOT NULL THEN LEAST(s.t0_scr_min, u.t0_uo_min)
                    ELSE COALESCE(s.t0_scr_min, u.t0_uo_min)
                END AS t0_min,
                CASE
                    WHEN s.t0_scr_min IS NOT NULL AND u.t0_uo_min IS NOT NULL AND ABS(s.t0_scr_min - u.t0_uo_min) <= 60 THEN 'both'
                    WHEN s.t0_scr_min IS NOT NULL AND (u.t0_uo_min IS NULL OR s.t0_scr_min < u.t0_uo_min) THEN 'scr'
                    ELSE 'uo'
                END AS stage3_trigger,
                r.first_rrt_min, r.last_rrt_min, r.first_rrt_modality,
                COALESCE(r.ever_crrt, 0) AS ever_crrt, COALESCE(r.ever_ihd, 0) AS ever_ihd
            FROM eligible_base b
            LEFT JOIN kdigo3_scr s ON b.stay_id = s.stay_id
            LEFT JOIN kdigo3_uo u ON b.stay_id = u.stay_id
            LEFT JOIN rrt_summary r ON b.stay_id = r.stay_id
            WHERE s.t0_scr_min IS NOT NULL OR u.t0_uo_min IS NOT NULL
        ),
        dedup AS (
            SELECT *, ROW_NUMBER() OVER (PARTITION BY uniquepid ORDER BY stay_id) AS pat_rn
            FROM raw_s3
        )
        SELECT * FROM dedup WHERE pat_rn = 1
    """)

    n_stage3 = con.execute("SELECT COUNT(*) FROM stage3_candidates").fetchone()[0]

    con.execute(f"""
        CREATE TABLE urgent_flags AS
        SELECT
            c.stay_id,
            MAX(CASE WHEN l.lab_name='k' AND l.val > {config.URGENT_K_THRESHOLD} AND l.offset_min BETWEEN c.t0_min - 720 AND c.t0_min THEN 1 ELSE 0 END) AS urgent_k,
            MAX(CASE WHEN l.lab_name='ph' AND l.val < {config.URGENT_PH_THRESHOLD} AND l.offset_min BETWEEN c.t0_min - 720 AND c.t0_min THEN 1 ELSE 0 END) AS urgent_ph,
            MAX(CASE WHEN l.lab_name='hco3' AND l.val < {config.URGENT_HCO3_THRESHOLD} AND l.offset_min BETWEEN c.t0_min - 720 AND c.t0_min THEN 1 ELSE 0 END) AS urgent_hco3,
            MIN(l.offset_min) FILTER (
                WHERE l.offset_min > c.t0_min
                  AND (
                      (l.lab_name='k' AND l.val > {config.URGENT_K_THRESHOLD})
                      OR (l.lab_name='ph' AND l.val < {config.URGENT_PH_THRESHOLD})
                      OR (l.lab_name='hco3' AND l.val < {config.URGENT_HCO3_THRESHOLD})
                  )
            ) AS first_emergent_post_t0_min
        FROM stage3_candidates c
        LEFT JOIN cohort_labs l ON c.stay_id = l.stay_id
        GROUP BY c.stay_id
    """)

    con.execute("""
        CREATE TABLE final_core AS
        SELECT c.*, u.first_emergent_post_t0_min
        FROM stage3_candidates c
        LEFT JOIN urgent_flags u ON c.stay_id = u.stay_id
        WHERE (c.first_rrt_min IS NULL OR c.first_rrt_min >= c.t0_min)
          AND (c.death_offset_min IS NULL OR c.death_offset_min > c.t0_min)
          AND COALESCE(u.urgent_k, 0) = 0 AND COALESCE(u.urgent_ph, 0) = 0 AND COALESCE(u.urgent_hco3, 0) = 0
    """)

    n_no_prior = con.execute("""
        SELECT COUNT(*) FROM stage3_candidates
        WHERE (first_rrt_min IS NULL OR first_rrt_min >= t0_min) AND (death_offset_min IS NULL OR death_offset_min > t0_min)
    """).fetchone()[0]
    n_final = con.execute("SELECT COUNT(*) FROM final_core").fetchone()[0]
    print(f"  eICU KDIGO Stage 3: {n_stage3:,} -> no prior RRT/death: {n_no_prior:,} -> excl. urgent T0: {n_final:,}")

    # ==========================================================================
    # STEP 4: Baseline Covariates, Code Status at T0, Outcomes & 6h TV Panel
    # ==========================================================================
    print("\n[eICU 6/6] Extracting harmonized baseline covariates, Code Status, and 6h panel...")
    con.execute("""
        CREATE TABLE base_labs AS
        SELECT
            c.stay_id,
            ARG_MAX(l.val, l.offset_min) FILTER (WHERE l.lab_name='scr') AS scr_t0,
            ARG_MAX(l.val, l.offset_min) FILTER (WHERE l.lab_name='k') AS k_t0,
            ARG_MAX(l.val, l.offset_min) FILTER (WHERE l.lab_name='hco3') AS hco3_t0,
            ARG_MAX(l.val, l.offset_min) FILTER (WHERE l.lab_name='ph') AS ph_t0,
            ARG_MAX(l.val, l.offset_min) FILTER (WHERE l.lab_name='lactate') AS lactate_t0,
            ARG_MAX(l.val, l.offset_min) FILTER (WHERE l.lab_name='bun') AS bun_t0,
            ARG_MAX(l.val, l.offset_min) FILTER (WHERE l.lab_name='albumin') AS albumin_t0,
            ARG_MAX(l.val, l.offset_min) FILTER (WHERE l.lab_name='platelets') AS platelets_t0,
            ARG_MAX(l.val, l.offset_min) FILTER (WHERE l.lab_name='wbc') AS wbc_t0,
            ARG_MAX(l.val, l.offset_min) FILTER (WHERE l.lab_name='bilirubin') AS bilirubin_t0,
            ARG_MAX(l.val, l.offset_min) FILTER (WHERE l.lab_name='hb') AS hb_t0,
            ARG_MAX(l.val, l.offset_min) FILTER (WHERE l.lab_name='sodium') AS sodium_t0
        FROM final_core c
        INNER JOIN cohort_labs l ON c.stay_id = l.stay_id
        WHERE l.offset_min BETWEEN c.t0_min - 1440 AND c.t0_min
        GROUP BY c.stay_id
    """)

    con.execute("""
        CREATE TABLE base_support AS
        WITH vaso AS (
            SELECT c.stay_id, 1 AS vasopressor_t0
            FROM final_core c INNER JOIN cohort_vaso v ON c.stay_id = v.stay_id
            WHERE v.offset_min BETWEEN c.t0_min - 360 AND c.t0_min GROUP BY c.stay_id
        ),
        imv AS (
            SELECT c.stay_id, 1 AS imv_t0
            FROM final_core c INNER JOIN cohort_imv m ON c.stay_id = m.stay_id
            WHERE m.offset_min BETWEEN c.t0_min - 1440 AND c.t0_min GROUP BY c.stay_id
        ),
        mp AS (
            SELECT c.stay_id, MEDIAN(m.map_val) AS map_t0
            FROM final_core c INNER JOIN cohort_map m ON c.stay_id = m.stay_id
            WHERE m.offset_min BETWEEN c.t0_min - 360 AND c.t0_min GROUP BY c.stay_id
        ),
        uo AS (
            SELECT c.stay_id, SUM(u.uo_ml) / (MAX(c.weight_kg) * 24.0) AS uo_24h_ml_kg_h_t0
            FROM final_core c INNER JOIN cohort_uo u ON c.stay_id = u.stay_id
            WHERE u.offset_min BETWEEN c.t0_min - 1440 AND c.t0_min GROUP BY c.stay_id
        ),
        cs AS (
            SELECT c.stay_id,
                   MAX(CASE WHEN cl.offset_min <= c.t0_min + 120 AND cl.cs_cat IN ('DNR_DNI', 'CMO') THEN 1 ELSE 0 END) AS any_limit_at_t0,
                   MAX(CASE WHEN cl.cs_cat = 'CMO' THEN 1 ELSE 0 END) AS cmo_ever_icu
            FROM final_core c LEFT JOIN cohort_code cl ON c.stay_id = cl.stay_id
            GROUP BY c.stay_id
        ),
        scr_30d AS (
            SELECT c.stay_id, ARG_MAX(l.val, l.offset_min) AS scr_last_30d
            FROM final_core c INNER JOIN cohort_labs l ON c.stay_id = l.stay_id
            WHERE l.lab_name='scr' AND l.offset_min BETWEEN c.t0_min + 1440 AND LEAST(c.hospitaldischargeoffset, c.t0_min + 43200)
            GROUP BY c.stay_id
        )
        SELECT
            c.stay_id,
            COALESCE(v.vasopressor_t0, 0) AS vasopressor_t0,
            GREATEST(COALESCE(m.imv_t0, 0), CASE WHEN c.t0_min <= 1440 THEN c.ap_vent_d1 ELSE 0 END) AS imv_t0,
            mp.map_t0, u.uo_24h_ml_kg_h_t0,
            COALESCE(cs.any_limit_at_t0, 0) AS any_limit_at_t0,
            COALESCE(cs.cmo_ever_icu, 0) AS cmo_ever_icu,
            s.scr_last_30d
        FROM final_core c
        LEFT JOIN vaso v ON c.stay_id = v.stay_id
        LEFT JOIN imv m ON c.stay_id = m.stay_id
        LEFT JOIN mp ON c.stay_id = mp.stay_id
        LEFT JOIN uo u ON c.stay_id = u.stay_id
        LEFT JOIN cs ON c.stay_id = cs.stay_id
        LEFT JOIN scr_30d s ON c.stay_id = s.stay_id
    """)

    df_base = con.execute("""
        SELECT
            'eICU' AS database,
            c.uniquepid AS patient_id,
            c.stay_id,
            c.hospitalid,
            c.teachingstatus,
            c.region,
            c.gender, c.age, c.weight_kg,
            c.cancer_subtype, c.has_heme_cancer, c.has_metastatic_cancer, c.has_solid_cancer,
            c.ckd, c.liver_disease, c.sepsis_icd, c.diabetes,
            c.baseline_scr, c.baseline_scr_source, c.stage3_trigger,
            c.t0_min / 60.0 AS hours_icu_to_t0,
            (c.first_rrt_min - c.t0_min) / 60.0 AS rrt_hours_from_t0,
            (c.last_rrt_min - c.t0_min) / 60.0 AS last_rrt_hours_from_t0,
            c.first_rrt_modality, c.ever_crrt, c.ever_ihd,
            (c.first_emergent_post_t0_min - c.t0_min) / 60.0 AS emergent_hours_from_t0,
            (c.death_offset_min - c.t0_min) / 60.0 AS death_hours_from_t0,
            (c.unitdischargeoffset - c.t0_min) / 60.0 AS icu_out_hours_from_t0,
            (c.hospitaldischargeoffset - c.t0_min) / 60.0 AS hosp_disch_hours_from_t0,
            c.icu_expire_flag,
            c.hospital_expire_flag,
            CASE WHEN c.death_offset_min IS NOT NULL AND (c.death_offset_min - c.t0_min) <= 28 * 1440 THEN 1 ELSE 0 END AS death_28d,
            CASE
                WHEN (c.death_offset_min IS NOT NULL AND (c.death_offset_min - c.t0_min) <= 30 * 1440)
                  OR (c.last_rrt_min IS NOT NULL AND c.last_rrt_min >= LEAST(c.hospitaldischargeoffset, c.t0_min + 30*1440) - 2880)
                  OR (bs.scr_last_30d IS NOT NULL AND c.baseline_scr IS NOT NULL AND bs.scr_last_30d >= 2.0 * c.baseline_scr)
                THEN 1 ELSE 0
            END AS make30,
            bs.any_limit_at_t0,
            CASE WHEN bs.any_limit_at_t0 = 0 THEN 1 ELSE 0 END AS full_code_at_t0,
            bs.cmo_ever_icu,
            bl.scr_t0, bl.k_t0, bl.hco3_t0, bl.ph_t0, bl.lactate_t0, bl.bun_t0,
            bl.albumin_t0, bl.platelets_t0, bl.wbc_t0, bl.bilirubin_t0, bl.hb_t0, bl.sodium_t0,
            bs.vasopressor_t0, bs.imv_t0, bs.map_t0, bs.uo_24h_ml_kg_h_t0, bs.scr_last_30d
        FROM final_core c
        LEFT JOIN base_labs bl ON c.stay_id = bl.stay_id
        LEFT JOIN base_support bs ON c.stay_id = bs.stay_id
    """).df()

    df_panel = con.execute("""
        WITH blocks AS (
            SELECT c.stay_id, c.weight_kg, b.block_idx, b.block_idx * 6 AS block_start_hr,
                   c.t0_min + b.block_idx * 360 AS blk_min
            FROM final_core c CROSS JOIN (SELECT range AS block_idx FROM range(0, 8)) b
        ),
        tl AS (
            SELECT bk.stay_id, bk.block_idx,
                   ARG_MAX(l.val, l.offset_min) FILTER (WHERE l.lab_name='scr') AS tv_scr,
                   ARG_MAX(l.val, l.offset_min) FILTER (WHERE l.lab_name='k') AS tv_k,
                   ARG_MAX(l.val, l.offset_min) FILTER (WHERE l.lab_name='hco3') AS tv_hco3,
                   ARG_MAX(l.val, l.offset_min) FILTER (WHERE l.lab_name='lactate') AS tv_lactate,
                   ARG_MAX(l.val, l.offset_min) FILTER (WHERE l.lab_name='bun') AS tv_bun
            FROM blocks bk INNER JOIN cohort_labs l ON l.stay_id = bk.stay_id
            WHERE l.offset_min BETWEEN bk.blk_min - 1440 AND bk.blk_min
            GROUP BY bk.stay_id, bk.block_idx
        ),
        tv AS (
            SELECT bk.stay_id, bk.block_idx, 1 AS tv_vasopressor
            FROM blocks bk INNER JOIN cohort_vaso v ON v.stay_id = bk.stay_id
            WHERE v.offset_min BETWEEN bk.blk_min - 360 AND bk.blk_min
            GROUP BY bk.stay_id, bk.block_idx
        ),
        ti AS (
            SELECT bk.stay_id, bk.block_idx, 1 AS tv_imv
            FROM blocks bk INNER JOIN cohort_imv m ON m.stay_id = bk.stay_id
            WHERE m.offset_min BETWEEN bk.blk_min - 1440 AND bk.blk_min
            GROUP BY bk.stay_id, bk.block_idx
        ),
        tu AS (
            SELECT bk.stay_id, bk.block_idx, SUM(u.uo_ml) / (MAX(bk.weight_kg) * 6.0) AS tv_uo_6h_ml_kg_h
            FROM blocks bk INNER JOIN cohort_uo u ON u.stay_id = bk.stay_id
            WHERE u.offset_min > bk.blk_min - 360 AND u.offset_min <= bk.blk_min
            GROUP BY bk.stay_id, bk.block_idx
        )
        SELECT bk.stay_id, bk.block_idx, bk.block_start_hr,
               tl.tv_scr, tl.tv_k, tl.tv_hco3, tl.tv_lactate, tl.tv_bun,
               COALESCE(tv.tv_vasopressor, 0) AS tv_vasopressor,
               COALESCE(ti.tv_imv, 0) AS tv_imv,
               COALESCE(tu.tv_uo_6h_ml_kg_h, 0.0) AS tv_uo_6h_ml_kg_h
        FROM blocks bk
        LEFT JOIN tl ON bk.stay_id = tl.stay_id AND bk.block_idx = tl.block_idx
        LEFT JOIN tv ON bk.stay_id = tv.stay_id AND bk.block_idx = tv.block_idx
        LEFT JOIN ti ON bk.stay_id = ti.stay_id AND bk.block_idx = ti.block_idx
        LEFT JOIN tu ON bk.stay_id = tu.stay_id AND bk.block_idx = tu.block_idx
    """).df()

    df_base.to_parquet(config.OUTPUT_DIR / "cohort_eicu.parquet", index=False)
    df_panel.to_parquet(config.OUTPUT_DIR / "panel_eicu.parquet", index=False)

    flow = {
        "database": "eICU-CRD 2.0",
        "n_hospitals_eligible": int(df_base["hospitalid"].nunique()),
        "n_adult_cancer_patients": int(n_cancer_pts),
        "n_adult_cancer_stays": int(n_cancer_stays),
        "n_at_risk_patients": int(n_at_risk_pts),
        "n_kdigo_stage3_unique_patients": int(n_stage3),
        "n_excluded_prior_rrt_or_death": int(n_stage3 - n_no_prior),
        "n_excluded_urgent_t0": int(n_no_prior - n_final),
        "n_final_eligible_tte": int(n_final),
        "by_cancer_subtype": df_base["cancer_subtype"].value_counts().to_dict(),
        "by_stage3_trigger": df_base["stage3_trigger"].value_counts().to_dict(),
        "full_code_at_t0_n": int(df_base["full_code_at_t0"].sum()),
        "rrt_within_24h_count": int((df_base["rrt_hours_from_t0"] <= 24.0).sum()),
        "rrt_within_48h_count": int((df_base["rrt_hours_from_t0"] <= 48.0).sum()),
        "rrt_ever_post_t0_count": int(df_base["rrt_hours_from_t0"].notna().sum()),
        "crrt_first_modality_count": int((df_base["first_rrt_modality"] == "CRRT").sum()),
        "ihd_first_modality_count": int((df_base["first_rrt_modality"] == "IHD").sum()),
    }
    with open(config.OUTPUT_DIR / "flow_eicu.json", "w", encoding="utf-8") as f:
        json.dump(flow, f, indent=2)

    con.close()
    db_path.unlink(missing_ok=True)
    print(f"\nDONE eICU in {(time.time() - t0_wall)/60.0:.1f} min!")
    print(json.dumps(flow, indent=2))


if __name__ == "__main__":
    main()
