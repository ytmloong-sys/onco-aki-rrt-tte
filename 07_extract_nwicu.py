"""
Step 7: Harmonized DuckDB Extractor for NWICU 0.1.0 (Northwestern Medicine, Chicago, US)
Applies the exact same Target Trial Protocol (SCr KDIGO Stage 3 criteria since NWICU lacks outputevents,
using 365-day pre-ICU measured baseline SCr + race-free 2021 CKD-EPI fallback; both CRRT [740477] and IHD [704890];
out-of-hospital 28d/90d mortality via patients.dod + deathtime).
"""
import json
import time
import duckdb
import pandas as pd

import config

NW = config.NWICU_DIR.as_posix()


def main():
    t0_wall = time.time()
    db_path = config.OUTPUT_DIR / "work_nwicu_tte.duckdb"
    if db_path.exists():
        db_path.unlink()

    con = duckdb.connect(str(db_path))
    con.execute("SET memory_limit='6GB'; SET threads=4; SET preserve_insertion_order=false;")

    print("\n[NWICU 1/4] Identifying adult malignancy ICU stays & comorbidities...")
    con.execute(f"""
        CREATE TABLE nw_dx AS
        WITH dx AS (
            SELECT hadm_id, icd_version, UPPER(TRIM(CAST(icd_code AS VARCHAR))) AS code
            FROM read_csv_auto('{NW}/nw_hosp/diagnoses_icd.csv.gz', types={{'icd_code': 'VARCHAR'}})
        )
        SELECT
            hadm_id,
            MAX(CASE WHEN (icd_version=10 AND regexp_matches(code, '^C(8[1-9]|9[0-6])'))
                       OR (icd_version=9  AND regexp_matches(code, '^20[0-8]')) THEN 1 ELSE 0 END) AS has_heme_cancer,
            MAX(CASE WHEN (icd_version=10 AND regexp_matches(code, '^C(7[7-9]|80)'))
                       OR (icd_version=9  AND regexp_matches(code, '^19[6-9]')) THEN 1 ELSE 0 END) AS has_metastatic_cancer,
            MAX(CASE WHEN (icd_version=10 AND regexp_matches(code, '^C([0-6][0-9]|7[0-6]|97)') AND NOT regexp_matches(code, '^C44'))
                       OR (icd_version=9  AND regexp_matches(code, '^(1[4-6][0-9]|17[0-2]|17[4-9]|18[0-9]|19[0-5])')) THEN 1 ELSE 0 END) AS has_solid_cancer,
            MAX(CASE WHEN (icd_version=10 AND (code LIKE 'N186%' OR code LIKE 'Z992%' OR code LIKE 'Z49%'))
                       OR (icd_version=9  AND (code LIKE '5856%' OR code LIKE 'V451%' OR code LIKE 'V56%')) THEN 1 ELSE 0 END) AS has_eskd,
            MAX(CASE WHEN (icd_version=10 AND code LIKE 'Z940%') OR (icd_version=9 AND code LIKE 'V420%') THEN 1 ELSE 0 END) AS has_ktx,
            MAX(CASE WHEN (icd_version=10 AND code LIKE 'N18%') OR (icd_version=9 AND code LIKE '585%') THEN 1 ELSE 0 END) AS ckd,
            MAX(CASE WHEN (icd_version=10 AND (code LIKE 'K70%' OR code LIKE 'K72%' OR code LIKE 'K74%'))
                       OR (icd_version=9  AND (code LIKE '571%' OR code LIKE '572%')) THEN 1 ELSE 0 END) AS liver_disease,
            MAX(CASE WHEN (icd_version=10 AND (code LIKE 'A40%' OR code LIKE 'A41%' OR code LIKE 'R652%'))
                       OR (icd_version=9  AND (code LIKE '038%' OR code LIKE '99591%' OR code LIKE '99592%' OR code LIKE '78552%')) THEN 1 ELSE 0 END) AS sepsis_icd,
            MAX(CASE WHEN (icd_version=10 AND regexp_matches(code, '^E1[0-4]')) OR (icd_version=9 AND code LIKE '250%') THEN 1 ELSE 0 END) AS diabetes
        FROM dx
        GROUP BY hadm_id
        HAVING has_heme_cancer=1 OR has_metastatic_cancer=1 OR has_solid_cancer=1
    """)

    con.execute(f"""
        CREATE TABLE all_cancer_nw AS
        SELECT
            i.subject_id, i.hadm_id, i.stay_id,
            CAST(i.intime AS TIMESTAMP) AS intime,
            CAST(i.outtime AS TIMESTAMP) AS outtime,
            p.gender, p.anchor_age AS age,
            CAST(a.dischtime AS TIMESTAMP) AS dischtime,
            CAST(a.deathtime AS TIMESTAMP) AS deathtime,
            a.hospital_expire_flag,
            CASE
                WHEN a.deathtime IS NOT NULL THEN CAST(a.deathtime AS TIMESTAMP)
                WHEN p.dod IS NOT NULL THEN GREATEST(CAST(p.dod AS TIMESTAMP) + INTERVAL '23 hours 59 minutes', CAST(a.dischtime AS TIMESTAMP))
                ELSE NULL
            END AS death_time,
            c.has_heme_cancer, c.has_metastatic_cancer, c.has_solid_cancer,
            CASE WHEN c.has_heme_cancer=1 THEN 'hematologic'
                 WHEN c.has_metastatic_cancer=1 THEN 'metastatic_solid'
                 ELSE 'non_metastatic_solid' END AS cancer_subtype,
            c.has_eskd, c.has_ktx, c.ckd, c.liver_disease, c.sepsis_icd, c.diabetes,
            CASE
                WHEN p.gender = 'F' THEN 0.7 * POWER(75.0 / (142.0 * POWER(0.9938, p.anchor_age) * 1.012), -1.0 / 1.2)
                ELSE 0.9 * POWER(75.0 / (142.0 * POWER(0.9938, p.anchor_age)), -1.0 / 1.2)
            END AS ckdepi75_scr
        FROM read_csv_auto('{NW}/nw_icu/icustays.csv.gz') i
        INNER JOIN nw_dx c ON i.hadm_id = c.hadm_id
        INNER JOIN read_csv_auto('{NW}/nw_hosp/patients.csv.gz') p ON i.subject_id = p.subject_id
        INNER JOIN read_csv_auto('{NW}/nw_hosp/admissions.csv.gz') a ON i.hadm_id = a.hadm_id
        WHERE p.anchor_age >= 18
    """)

    con.execute("CREATE TABLE eligible_base AS SELECT * FROM all_cancer_nw WHERE has_eskd = 0 AND has_ktx = 0")
    n_cancer_pts = con.execute("SELECT COUNT(DISTINCT subject_id) FROM all_cancer_nw").fetchone()[0]
    n_cancer_stays = con.execute("SELECT COUNT(DISTINCT stay_id) FROM all_cancer_nw").fetchone()[0]
    n_at_risk = con.execute("SELECT COUNT(DISTINCT subject_id) FROM eligible_base").fetchone()[0]
    print(f"  NWICU adult cancer patients: {n_cancer_pts:,} ({n_cancer_stays:,} ICU stays) -> excl. ESKD/Tx: {n_at_risk:,}")

    print("\n[NWICU 2/4] Streaming labs, procedures (CRRT/IHD/IMV), charts (weight/BP), prescriptions (vaso)...")
    con.execute(f"""
        CREATE TABLE cohort_labs AS
        SELECT
            b.stay_id,
            CAST(l.charttime AS TIMESTAMP) AS charttime,
            CASE
                WHEN l.itemid = 100002 THEN 'scr'
                WHEN l.itemid IN (100011, 100047) THEN 'k'
                WHEN l.itemid = 100013 THEN 'hco3'
                WHEN l.itemid = 100031 THEN 'lactate'
                WHEN l.itemid = 100004 THEN 'bun'
                WHEN l.itemid = 100014 THEN 'platelets'
                WHEN l.itemid = 100020 THEN 'bilirubin'
                WHEN l.itemid = 100007 THEN 'hb'
                WHEN l.itemid IN (100010, 100050) THEN 'sodium'
            END AS lab_name,
            l.valuenum AS val
        FROM read_csv_auto('{NW}/nw_hosp/labevents.csv.gz') l
        INNER JOIN (SELECT subject_id, stay_id, intime, outtime FROM eligible_base) b ON l.subject_id = b.subject_id
        WHERE l.valuenum IS NOT NULL
          AND l.itemid IN (100002, 100011, 100047, 100013, 100031, 100004, 100014, 100020, 100007, 100010, 100050)
          AND CAST(l.charttime AS TIMESTAMP) BETWEEN b.intime - INTERVAL '365 days' AND b.outtime + INTERVAL '30 days'
    """)

    con.execute(f"""
        CREATE TABLE rrt_summary AS
        WITH r AS (
            SELECT
                p.stay_id,
                CAST(p.starttime AS TIMESTAMP) AS rrt_time,
                CASE WHEN p.itemid = 740477 THEN 'CRRT' WHEN p.itemid = 704890 THEN 'IHD' ELSE 'PD' END AS modality
            FROM read_csv_auto('{NW}/nw_icu/procedureevents.csv.gz') p
            INNER JOIN (SELECT stay_id FROM eligible_base) b ON p.stay_id = b.stay_id
            WHERE p.itemid IN (740477, 704890, 772042)
        ),
        ord AS (SELECT *, ROW_NUMBER() OVER (PARTITION BY stay_id ORDER BY rrt_time) AS rn FROM r)
        SELECT
            stay_id,
            MIN(rrt_time) AS first_rrt_time,
            MAX(rrt_time) AS last_rrt_time,
            MAX(CASE WHEN rn = 1 THEN modality END) AS first_rrt_modality,
            MAX(CASE WHEN modality = 'CRRT' THEN 1 ELSE 0 END) AS ever_crrt,
            MAX(CASE WHEN modality = 'IHD' THEN 1 ELSE 0 END) AS ever_ihd
        FROM ord GROUP BY stay_id
    """)

    con.execute(f"""
        CREATE TABLE cohort_imv AS
        SELECT p.stay_id, CAST(p.starttime AS TIMESTAMP) AS starttime, CAST(COALESCE(p.endtime, p.starttime) AS TIMESTAMP) AS endtime
        FROM read_csv_auto('{NW}/nw_icu/procedureevents.csv.gz') p
        INNER JOIN (SELECT stay_id FROM eligible_base) b ON p.stay_id = b.stay_id
        WHERE p.itemid = 787541
    """)

    con.execute(f"""
        CREATE TABLE cohort_vaso AS
        SELECT b.stay_id, CAST(rx.starttime AS TIMESTAMP) AS starttime, CAST(COALESCE(rx.stoptime, rx.starttime) AS TIMESTAMP) AS endtime
        FROM read_csv_auto('{NW}/nw_hosp/prescriptions.csv.gz') rx
        INNER JOIN (SELECT hadm_id, stay_id FROM eligible_base) b ON rx.hadm_id = b.hadm_id
        WHERE (
            lower(rx.drug) LIKE '%norepinephrine%' OR lower(rx.drug) LIKE '%vasopressin%'
            OR lower(rx.drug) LIKE '%dopamine%'
            OR (lower(rx.drug) LIKE '%phenylephrine%' AND lower(rx.drug) LIKE '%iv%')
            OR (lower(rx.drug) LIKE '%epinephrine%' AND lower(rx.drug) NOT LIKE '%lidocaine%'
                AND lower(rx.drug) NOT LIKE '%bupivacaine%' AND lower(rx.drug) NOT LIKE '%racemic%')
        )
    """)

    # Weight (NWICU 326531 is in OUNCES -> divide by 35.274!) and BP -> MAP
    con.execute(f"""
        CREATE TABLE cohort_vitals AS
        SELECT
            ch.stay_id, ch.itemid, CAST(ch.charttime AS TIMESTAMP) AS charttime, ch.valuenum
        FROM read_csv_auto('{NW}/nw_icu/chartevents.csv.gz') ch
        INNER JOIN (SELECT stay_id FROM eligible_base) b ON ch.stay_id = b.stay_id
        WHERE ch.itemid IN (326531, 320179, 320180, 320050, 320051) AND ch.valuenum IS NOT NULL
    """)

    con.execute("""
        CREATE TABLE patient_weights AS
        SELECT b.stay_id,
               COALESCE(
                   MEDIAN(v.valuenum / 35.274) FILTER (WHERE v.itemid = 326531 AND v.valuenum / 35.274 BETWEEN 30 AND 250),
                   CASE WHEN b.gender = 'M' THEN 80.0 ELSE 68.0 END
               ) AS weight_kg
        FROM eligible_base b LEFT JOIN cohort_vitals v ON b.stay_id = v.stay_id
        GROUP BY b.stay_id, b.gender
    """)

    print("\n[NWICU 3/4] Computing KDIGO Stage 3 (SCr criteria) Time Zero & exclusions...")
    con.execute("""
        CREATE TABLE kdigo3_scr AS
        WITH scr_all AS (
            SELECT l.stay_id, b.intime, b.outtime, b.ckd, b.ckdepi75_scr, l.charttime, l.val AS scr
            FROM cohort_labs l INNER JOIN eligible_base b ON l.stay_id = b.stay_id
            WHERE l.lab_name = 'scr' AND l.val BETWEEN 0.2 AND 25.0
        ),
        bl_raw AS (
            SELECT stay_id, MAX(ckd) AS ckd, MAX(ckdepi75_scr) AS ckdepi75_scr,
                   MIN(scr) FILTER (WHERE charttime BETWEEN intime - INTERVAL '365 days' AND intime - INTERVAL '6 hours') AS prior_365d,
                   MIN(scr) FILTER (WHERE charttime BETWEEN intime - INTERVAL '6 hours' AND intime + INTERVAL '24 hours') AS admit_24h
            FROM scr_all GROUP BY stay_id
        ),
        baseline AS (
            SELECT stay_id,
                   CASE
                       WHEN prior_365d IS NOT NULL THEN LEAST(prior_365d, COALESCE(admit_24h, prior_365d))
                       WHEN ckd = 0 AND admit_24h IS NOT NULL THEN LEAST(admit_24h, ckdepi75_scr)
                       ELSE admit_24h
                   END AS baseline_scr,
                   CASE
                       WHEN prior_365d IS NOT NULL THEN 'measured_prior_365d'
                       WHEN ckd = 0 AND admit_24h IS NOT NULL AND ckdepi75_scr < admit_24h THEN 'ckdepi75_imputed'
                       ELSE 'measured_icu_admit'
                   END AS baseline_scr_source
            FROM bl_raw
        ),
        scr_icu AS (
            SELECT s.stay_id, s.charttime, s.scr, bl.baseline_scr, bl.baseline_scr_source,
                   MIN(s.scr) OVER (PARTITION BY s.stay_id ORDER BY s.charttime RANGE BETWEEN INTERVAL '48 hours' PRECEDING AND CURRENT ROW) AS min_48h,
                   MIN(s.scr) OVER (PARTITION BY s.stay_id ORDER BY s.charttime RANGE BETWEEN INTERVAL '7 days' PRECEDING AND CURRENT ROW) AS min_7d
            FROM scr_all s INNER JOIN baseline bl ON s.stay_id = bl.stay_id
            WHERE s.charttime BETWEEN s.intime AND s.outtime AND bl.baseline_scr IS NOT NULL
        )
        SELECT stay_id, MIN(baseline_scr) AS baseline_scr, MAX(baseline_scr_source) AS baseline_scr_source,
               MIN(charttime) FILTER (
                   WHERE (scr >= 3.0 * LEAST(baseline_scr, min_7d))
                      OR (scr >= 4.0 AND (scr - min_48h >= 0.3 OR scr >= 1.5 * LEAST(baseline_scr, min_7d)))
               ) AS t0
        FROM scr_icu GROUP BY stay_id
    """)

    con.execute("""
        CREATE TABLE stage3_candidates AS
        WITH raw_s3 AS (
            SELECT b.*, w.weight_kg, s.baseline_scr, s.baseline_scr_source, s.t0, 'scr' AS stage3_trigger,
                   r.first_rrt_time, r.last_rrt_time, r.first_rrt_modality,
                   COALESCE(r.ever_crrt, 0) AS ever_crrt, COALESCE(r.ever_ihd, 0) AS ever_ihd
            FROM eligible_base b
            INNER JOIN kdigo3_scr s ON b.stay_id = s.stay_id AND s.t0 IS NOT NULL
            LEFT JOIN patient_weights w ON b.stay_id = w.stay_id
            LEFT JOIN rrt_summary r ON b.stay_id = r.stay_id
        ),
        dedup AS (SELECT *, ROW_NUMBER() OVER (PARTITION BY subject_id ORDER BY t0) AS rn FROM raw_s3)
        SELECT * FROM dedup WHERE rn = 1
    """)

    n_stage3 = con.execute("SELECT COUNT(*) FROM stage3_candidates").fetchone()[0]

    con.execute(f"""
        CREATE TABLE urgent_flags AS
        SELECT
            c.stay_id,
            MAX(CASE WHEN l.lab_name='k' AND l.val > {config.URGENT_K_THRESHOLD} AND l.charttime BETWEEN c.t0 - INTERVAL '12 hours' AND c.t0 THEN 1 ELSE 0 END) AS urgent_k,
            MAX(CASE WHEN l.lab_name='hco3' AND l.val < {config.URGENT_HCO3_THRESHOLD} AND l.charttime BETWEEN c.t0 - INTERVAL '12 hours' AND c.t0 THEN 1 ELSE 0 END) AS urgent_hco3,
            MIN(l.charttime) FILTER (
                WHERE l.charttime > c.t0 AND ((l.lab_name='k' AND l.val > {config.URGENT_K_THRESHOLD}) OR (l.lab_name='hco3' AND l.val < {config.URGENT_HCO3_THRESHOLD}))
            ) AS first_emergent_post_t0_time
        FROM stage3_candidates c LEFT JOIN cohort_labs l ON c.stay_id = l.stay_id
        GROUP BY c.stay_id
    """)

    con.execute("""
        CREATE TABLE final_core AS
        SELECT c.*, u.first_emergent_post_t0_time
        FROM stage3_candidates c LEFT JOIN urgent_flags u ON c.stay_id = u.stay_id
        WHERE (c.first_rrt_time IS NULL OR c.first_rrt_time >= c.t0)
          AND (c.death_time IS NULL OR c.death_time > c.t0)
          AND COALESCE(u.urgent_k, 0) = 0 AND COALESCE(u.urgent_hco3, 0) = 0
    """)
    n_no_prior = con.execute("SELECT COUNT(*) FROM stage3_candidates WHERE (first_rrt_time IS NULL OR first_rrt_time >= t0) AND (death_time IS NULL OR death_time > t0)").fetchone()[0]
    n_final = con.execute("SELECT COUNT(*) FROM final_core").fetchone()[0]
    print(f"  NWICU Stage 3: {n_stage3:,} -> no prior RRT/death: {n_no_prior:,} -> excl. urgent T0: {n_final:,}")

    print("\n[NWICU 4/4] Extracting baseline covariates, outcomes, and 6h time-varying panel...")
    con.execute("""
        CREATE TABLE base_labs AS
        SELECT
            c.stay_id,
            ARG_MAX(l.val, l.charttime) FILTER (WHERE l.lab_name='scr') AS scr_t0,
            ARG_MAX(l.val, l.charttime) FILTER (WHERE l.lab_name='k') AS k_t0,
            ARG_MAX(l.val, l.charttime) FILTER (WHERE l.lab_name='hco3') AS hco3_t0,
            ARG_MAX(l.val, l.charttime) FILTER (WHERE l.lab_name='lactate') AS lactate_t0,
            ARG_MAX(l.val, l.charttime) FILTER (WHERE l.lab_name='bun') AS bun_t0,
            ARG_MAX(l.val, l.charttime) FILTER (WHERE l.lab_name='platelets') AS platelets_t0,
            ARG_MAX(l.val, l.charttime) FILTER (WHERE l.lab_name='bilirubin') AS bilirubin_t0,
            ARG_MAX(l.val, l.charttime) FILTER (WHERE l.lab_name='hb') AS hb_t0,
            ARG_MAX(l.val, l.charttime) FILTER (WHERE l.lab_name='sodium') AS sodium_t0
        FROM final_core c INNER JOIN cohort_labs l ON c.stay_id = l.stay_id
        WHERE l.charttime BETWEEN c.t0 - INTERVAL '24 hours' AND c.t0
        GROUP BY c.stay_id
    """)

    con.execute("""
        CREATE TABLE base_support AS
        WITH vaso AS (
            SELECT c.stay_id, 1 AS vasopressor_t0
            FROM final_core c INNER JOIN cohort_vaso v ON c.stay_id = v.stay_id
            WHERE v.starttime <= c.t0 AND v.endtime >= c.t0 - INTERVAL '6 hours' GROUP BY c.stay_id
        ),
        imv AS (
            SELECT c.stay_id, 1 AS imv_t0
            FROM final_core c INNER JOIN cohort_imv m ON c.stay_id = m.stay_id
            WHERE m.starttime <= c.t0 AND m.endtime >= c.t0 - INTERVAL '6 hours' GROUP BY c.stay_id
        ),
        bp AS (
            SELECT c.stay_id,
                   (MEDIAN(v.valuenum) FILTER (WHERE v.itemid IN (320179, 320050) AND v.valuenum BETWEEN 40 AND 260)
                    + 2.0 * MEDIAN(v.valuenum) FILTER (WHERE v.itemid IN (320180, 320051) AND v.valuenum BETWEEN 20 AND 160)) / 3.0 AS map_t0
            FROM final_core c INNER JOIN cohort_vitals v ON c.stay_id = v.stay_id
            WHERE v.charttime BETWEEN c.t0 - INTERVAL '6 hours' AND c.t0 GROUP BY c.stay_id
        ),
        scr_30d AS (
            SELECT c.stay_id, ARG_MAX(l.val, l.charttime) AS scr_last_30d
            FROM final_core c INNER JOIN cohort_labs l ON c.stay_id = l.stay_id
            WHERE l.lab_name='scr' AND l.charttime BETWEEN c.t0 + INTERVAL '24 hours' AND LEAST(c.dischtime, c.t0 + INTERVAL '30 days')
            GROUP BY c.stay_id
        )
        SELECT c.stay_id, COALESCE(v.vasopressor_t0, 0) AS vasopressor_t0, COALESCE(m.imv_t0, 0) AS imv_t0,
               bp.map_t0, s.scr_last_30d
        FROM final_core c
        LEFT JOIN vaso v ON c.stay_id = v.stay_id
        LEFT JOIN imv m ON c.stay_id = m.stay_id
        LEFT JOIN bp ON c.stay_id = bp.stay_id
        LEFT JOIN scr_30d s ON c.stay_id = s.stay_id
    """)

    df_base = con.execute("""
        SELECT
            'NWICU' AS database,
            CAST(c.subject_id AS VARCHAR) AS patient_id,
            c.stay_id, c.gender, c.age, c.weight_kg,
            c.cancer_subtype, c.has_heme_cancer, c.has_metastatic_cancer, c.has_solid_cancer,
            c.ckd, c.liver_disease, c.sepsis_icd, c.diabetes,
            c.baseline_scr, c.baseline_scr_source, c.stage3_trigger,
            DATE_DIFF('minute', c.intime, c.t0) / 60.0 AS hours_icu_to_t0,
            DATE_DIFF('minute', c.t0, c.first_rrt_time) / 60.0 AS rrt_hours_from_t0,
            DATE_DIFF('minute', c.t0, c.last_rrt_time) / 60.0 AS last_rrt_hours_from_t0,
            c.first_rrt_modality, c.ever_crrt, c.ever_ihd,
            DATE_DIFF('minute', c.t0, c.first_emergent_post_t0_time) / 60.0 AS emergent_hours_from_t0,
            DATE_DIFF('minute', c.t0, c.death_time) / 60.0 AS death_hours_from_t0,
            DATE_DIFF('minute', c.t0, c.outtime) / 60.0 AS icu_out_hours_from_t0,
            DATE_DIFF('minute', c.t0, c.dischtime) / 60.0 AS hosp_disch_hours_from_t0,
            c.hospital_expire_flag,
            CASE WHEN c.death_time IS NOT NULL AND DATE_DIFF('minute', c.t0, c.death_time) <= 28 * 1440 THEN 1 ELSE 0 END AS death_28d,
            CASE WHEN c.death_time IS NOT NULL AND DATE_DIFF('minute', c.t0, c.death_time) <= 90 * 1440 THEN 1 ELSE 0 END AS death_90d,
            CASE
                WHEN (c.death_time IS NOT NULL AND DATE_DIFF('minute', c.t0, c.death_time) <= 30 * 1440)
                  OR (c.last_rrt_time IS NOT NULL AND c.last_rrt_time >= LEAST(c.dischtime, c.t0 + INTERVAL '30 days') - INTERVAL '48 hours')
                  OR (bs.scr_last_30d IS NOT NULL AND c.baseline_scr IS NOT NULL AND bs.scr_last_30d >= 2.0 * c.baseline_scr)
                THEN 1 ELSE 0
            END AS make30,
            bl.scr_t0, bl.k_t0, bl.hco3_t0, CAST(NULL AS DOUBLE) AS ph_t0, bl.lactate_t0, bl.bun_t0,
            CAST(NULL AS DOUBLE) AS albumin_t0, bl.platelets_t0, bl.bilirubin_t0, bl.hb_t0, bl.sodium_t0,
            bs.vasopressor_t0, bs.imv_t0, bs.map_t0, CAST(NULL AS DOUBLE) AS uo_24h_ml_kg_h_t0, bs.scr_last_30d
        FROM final_core c
        LEFT JOIN base_labs bl ON c.stay_id = bl.stay_id
        LEFT JOIN base_support bs ON c.stay_id = bs.stay_id
    """).df()

    df_panel = con.execute("""
        WITH blocks AS (
            SELECT c.stay_id, b.block_idx, b.block_idx * 6 AS block_start_hr,
                   c.t0 + (b.block_idx * 6) * INTERVAL '1 hour' AS blk_t
            FROM final_core c CROSS JOIN (SELECT range AS block_idx FROM range(0, 8)) b
        ),
        tl AS (
            SELECT bk.stay_id, bk.block_idx,
                   ARG_MAX(l.val, l.charttime) FILTER (WHERE l.lab_name='scr') AS tv_scr,
                   ARG_MAX(l.val, l.charttime) FILTER (WHERE l.lab_name='k') AS tv_k,
                   ARG_MAX(l.val, l.charttime) FILTER (WHERE l.lab_name='hco3') AS tv_hco3,
                   ARG_MAX(l.val, l.charttime) FILTER (WHERE l.lab_name='lactate') AS tv_lactate,
                   ARG_MAX(l.val, l.charttime) FILTER (WHERE l.lab_name='bun') AS tv_bun
            FROM blocks bk INNER JOIN cohort_labs l ON l.stay_id = bk.stay_id
            WHERE l.charttime BETWEEN bk.blk_t - INTERVAL '24 hours' AND bk.blk_t
            GROUP BY bk.stay_id, bk.block_idx
        ),
        tv AS (
            SELECT bk.stay_id, bk.block_idx, 1 AS tv_vasopressor
            FROM blocks bk INNER JOIN cohort_vaso v ON v.stay_id = bk.stay_id
            WHERE v.starttime <= bk.blk_t AND v.endtime >= bk.blk_t - INTERVAL '6 hours'
            GROUP BY bk.stay_id, bk.block_idx
        ),
        ti AS (
            SELECT bk.stay_id, bk.block_idx, 1 AS tv_imv
            FROM blocks bk INNER JOIN cohort_imv m ON m.stay_id = bk.stay_id
            WHERE m.starttime <= bk.blk_t AND m.endtime >= bk.blk_t - INTERVAL '6 hours'
            GROUP BY bk.stay_id, bk.block_idx
        )
        SELECT bk.stay_id, bk.block_idx, bk.block_start_hr,
               tl.tv_scr, tl.tv_k, tl.tv_hco3, tl.tv_lactate, tl.tv_bun,
               COALESCE(tv.tv_vasopressor, 0) AS tv_vasopressor,
               COALESCE(ti.tv_imv, 0) AS tv_imv,
               0.0 AS tv_uo_6h_ml_kg_h
        FROM blocks bk
        LEFT JOIN tl ON bk.stay_id = tl.stay_id AND bk.block_idx = tl.block_idx
        LEFT JOIN tv ON bk.stay_id = tv.stay_id AND bk.block_idx = tv.block_idx
        LEFT JOIN ti ON bk.stay_id = ti.stay_id AND bk.block_idx = ti.block_idx
    """).df()

    df_base.to_parquet(config.OUTPUT_DIR / "cohort_nwicu.parquet", index=False)
    df_panel.to_parquet(config.OUTPUT_DIR / "panel_nwicu.parquet", index=False)

    flow = {
        "database": "NWICU 0.1.0",
        "n_adult_cancer_patients": int(n_cancer_pts),
        "n_adult_cancer_stays": int(n_cancer_stays),
        "n_at_risk_patients": int(n_at_risk),
        "n_kdigo_stage3_unique_patients": int(n_stage3),
        "n_excluded_prior_rrt_or_death": int(n_stage3 - n_no_prior),
        "n_excluded_urgent_t0": int(n_no_prior - n_final),
        "n_final_eligible_tte": int(n_final),
        "by_cancer_subtype": df_base["cancer_subtype"].value_counts().to_dict(),
        "rrt_within_24h_count": int((df_base["rrt_hours_from_t0"] <= 24.0).sum()),
        "rrt_within_48h_count": int((df_base["rrt_hours_from_t0"] <= 48.0).sum()),
        "rrt_ever_post_t0_count": int(df_base["rrt_hours_from_t0"].notna().sum()),
        "crrt_first_modality_count": int((df_base["first_rrt_modality"] == "CRRT").sum()),
        "ihd_first_modality_count": int((df_base["first_rrt_modality"] == "IHD").sum()),
    }
    with open(config.OUTPUT_DIR / "flow_nwicu.json", "w", encoding="utf-8") as f:
        json.dump(flow, f, indent=2)

    con.close()
    db_path.unlink(missing_ok=True)
    print(f"\nDONE NWICU in {(time.time() - t0_wall)/60.0:.1f} min!")
    print(json.dumps(flow, indent=2))


if __name__ == "__main__":
    main()
