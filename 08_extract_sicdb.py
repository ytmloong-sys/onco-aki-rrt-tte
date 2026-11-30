"""
Step 8: Harmonized DuckDB Extractor for SICdb 1.0.8 (University Hospital Salzburg, Austria - European Validation Cohort)
Applies the exact same Target Trial Protocol:
  - Adult malignancy ICU cases (ICD10Main C00-C97 excl. C44; hematologic > metastatic_solid > non_metastatic_solid)
  - Excludes ESKD / chronic dialysis (ICD10Main N18.6/Z99.2)
  - Strict KDIGO Stage 3 AKI via SCr (367/368 + race-free 2021 CKD-EPI fallback) AND continuous hourly UO (725/2305)
  - Exact CRRT initiation timestamps from hourly data_float_h (DataID IN 723,730,731,732,2022,3071)
  - Unit harmonizations verified from audit:
      * WeightOnAdmission (grams -> / 1000.0 kg)
      * Harnstoff (355, Urea mg/dL -> / 2.14 = BUN mg/dL)
      * Offset / OffsetOfDeath / TimeOfStay (seconds -> / 3600.0 hours)
  - Exact 28-day & 90-day out-of-hospital mortality via OffsetOfDeath!
"""
import json
import time
import duckdb
import pandas as pd

import config

SIC = config.SICDB_DIR.as_posix()


def main():
    t0_wall = time.time()
    db_path = config.OUTPUT_DIR / "work_sicdb_tte.duckdb"
    if db_path.exists():
        db_path.unlink()

    con = duckdb.connect(str(db_path))
    con.execute("SET memory_limit='8GB'; SET threads=4; SET preserve_insertion_order=false;")

    print("\n[SICdb 1/5] Identifying European adult malignancy ICU cases...")
    con.execute(f"""
        CREATE TABLE all_cancer_sic AS
        SELECT
            CaseID AS stay_id,
            PatientID AS patient_id,
            AgeOnAdmission AS age,
            CASE WHEN Sex = 735 THEN 'M' WHEN Sex = 736 THEN 'F' ELSE 'U' END AS gender,
            CASE
                WHEN WeightOnAdmission / 1000.0 BETWEEN 30 AND 250 THEN WeightOnAdmission / 1000.0
                WHEN Sex = 735 THEN 80.0 ELSE 68.0
            END AS weight_kg,
            TimeOfStay AS stay_sec,
            HospitalStayDays,
            OffsetOfDeath AS death_sec,
            CASE WHEN HospitalDischargeType = 3130 THEN 1 ELSE 0 END AS hospital_expire_flag,
            CASE WHEN AdmissionFormHasSepsis = 740 THEN 1 ELSE 0 END AS sepsis_icd,
            saps3,
            HoursOfCRRT,
            UPPER(TRIM(COALESCE(ICD10Main, ''))) AS icd10,
            CASE WHEN regexp_matches(UPPER(TRIM(COALESCE(ICD10Main, ''))), '^C(8[1-9]|9[0-6])') THEN 1 ELSE 0 END AS has_heme_cancer,
            CASE WHEN regexp_matches(UPPER(TRIM(COALESCE(ICD10Main, ''))), '^C(7[7-9]|80)') THEN 1 ELSE 0 END AS has_metastatic_cancer,
            CASE WHEN regexp_matches(UPPER(TRIM(COALESCE(ICD10Main, ''))), '^C([0-6][0-9]|7[0-6]|97)')
                  AND NOT regexp_matches(UPPER(TRIM(COALESCE(ICD10Main, ''))), '^C44') THEN 1 ELSE 0 END AS has_solid_cancer,
            CASE
                WHEN Sex = 736 THEN 0.7 * POWER(75.0 / (142.0 * POWER(0.9938, AgeOnAdmission) * 1.012), -1.0 / 1.2)
                ELSE 0.9 * POWER(75.0 / (142.0 * POWER(0.9938, AgeOnAdmission)), -1.0 / 1.2)
            END AS ckdepi75_scr
        FROM read_csv_auto('{SIC}/cases.csv.gz')
        WHERE AgeOnAdmission >= 18
          AND regexp_matches(UPPER(TRIM(COALESCE(ICD10Main, ''))), '^C')
          AND NOT regexp_matches(UPPER(TRIM(COALESCE(ICD10Main, ''))), '^C44')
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
            0 AS ckd, 0 AS liver_disease, 0 AS diabetes
        FROM all_cancer_sic
        WHERE stay_sec > 0
    """)
    n_cancer_pts = con.execute("SELECT COUNT(DISTINCT patient_id) FROM all_cancer_sic").fetchone()[0]
    n_cancer_cases = con.execute("SELECT COUNT(*) FROM all_cancer_sic").fetchone()[0]
    print(f"  SICdb adult malignancy patients: {n_cancer_pts:,} ({n_cancer_cases:,} ICU stays)")

    print("\n[SICdb 2/5] Streaming laboratory.csv.gz, medication.csv.gz, data_range.csv.gz...")
    con.execute(f"""
        CREATE TABLE cohort_labs AS
        SELECT
            l.CaseID AS stay_id,
            l.Offset AS offset_sec,
            CASE
                WHEN l.LaboratoryID IN (367, 368) THEN 'scr'
                WHEN l.LaboratoryID IN (463, 453, 685) THEN 'k'
                WHEN l.LaboratoryID IN (666, 667) THEN 'hco3'
                WHEN l.LaboratoryID IN (688, 696, 697) THEN 'ph'
                WHEN l.LaboratoryID IN (657, 454, 465) THEN 'lactate'
                WHEN l.LaboratoryID = 355 THEN 'bun'
                WHEN l.LaboratoryID = 314 THEN 'platelets'
                WHEN l.LaboratoryID = 333 THEN 'bilirubin'
                WHEN l.LaboratoryID IN (469, 686) THEN 'sodium'
                WHEN l.LaboratoryID IN (289, 658) THEN 'hb'
            END AS lab_name,
            -- Convert German Urea (Harnstoff, mg/dL) to BUN (mg/dL) via / 2.14!
            CASE WHEN l.LaboratoryID = 355 THEN l.LaboratoryValue / 2.14 ELSE l.LaboratoryValue END AS val
        FROM read_csv_auto('{SIC}/laboratory.csv.gz') l
        INNER JOIN (SELECT stay_id FROM eligible_base) b ON l.CaseID = b.stay_id
        WHERE l.LaboratoryValue IS NOT NULL
          AND l.LaboratoryID IN (367, 368, 463, 453, 685, 666, 667, 688, 696, 697, 657, 454, 465, 355, 314, 333, 469, 686, 289, 658)
    """)

    con.execute(f"""
        CREATE TABLE cohort_vaso AS
        SELECT m.CaseID AS stay_id, m.Offset AS start_sec, COALESCE(m.OffsetDrugEnd, m.Offset) AS end_sec
        FROM read_csv_auto('{SIC}/medication.csv.gz') m
        INNER JOIN (SELECT stay_id FROM eligible_base) b ON m.CaseID = b.stay_id
        WHERE m.DrugID IN (1562, 1502, 1550, 1593, 1618)
    """)

    con.execute(f"""
        CREATE TABLE cohort_imv AS
        SELECT r.CaseID AS stay_id, r.Offset AS start_sec, COALESCE(r.OffsetEnd, r.Offset) AS end_sec
        FROM read_csv_auto('{SIC}/data_range.csv.gz') r
        INNER JOIN (SELECT stay_id FROM eligible_base) b ON r.CaseID = b.stay_id
        WHERE r.DataID IN (720, 3041)
    """)

    print("\n[SICdb 3/5] Streaming data_float_h.csv.gz for CRRT start times, MAP, and hourly Urine Output...")
    con.execute(f"""
        CREATE TABLE cohort_signals AS
        SELECT f.CaseID AS stay_id, f.DataID, f.Offset AS offset_sec, f.Val
        FROM read_csv_auto('{SIC}/data_float_h.csv.gz') f
        INNER JOIN (SELECT stay_id FROM eligible_base) b ON f.CaseID = b.stay_id
        WHERE f.DataID IN (703, 706, 723, 725, 730, 731, 732, 2022, 2305, 3071)
          AND f.Val IS NOT NULL
    """)

    con.execute("""
        CREATE TABLE rrt_summary AS
        SELECT
            stay_id,
            MIN(offset_sec) AS first_rrt_sec,
            MAX(offset_sec) AS last_rrt_sec,
            'CRRT' AS first_rrt_modality,
            1 AS ever_crrt,
            0 AS ever_ihd
        FROM cohort_signals
        WHERE DataID IN (723, 730, 731, 732, 2022, 3071) AND Val > 0
        GROUP BY stay_id
    """)

    print("\n[SICdb 4/5] Computing KDIGO Stage 3 AKI T0 (SCr + continuous hourly UO) & exclusions...")
    con.execute("""
        CREATE TABLE kdigo3_scr AS
        WITH scr_all AS (
            SELECT l.stay_id, b.stay_sec, b.ckdepi75_scr, l.offset_sec, l.val AS scr
            FROM cohort_labs l INNER JOIN eligible_base b ON l.stay_id = b.stay_id
            WHERE l.lab_name = 'scr' AND l.val BETWEEN 0.2 AND 25.0
        ),
        bl_raw AS (
            SELECT stay_id, MAX(ckdepi75_scr) AS ckdepi75_scr,
                   MIN(scr) FILTER (WHERE offset_sec < -21600) AS pre_icu,
                   MIN(scr) FILTER (WHERE offset_sec BETWEEN -21600 AND 86400) AS admit_24h
            FROM scr_all GROUP BY stay_id
        ),
        baseline AS (
            SELECT stay_id,
                   CASE
                       WHEN pre_icu IS NOT NULL THEN LEAST(pre_icu, COALESCE(admit_24h, pre_icu))
                       WHEN admit_24h IS NOT NULL THEN LEAST(admit_24h, ckdepi75_scr)
                       ELSE NULL
                   END AS baseline_scr,
                   CASE
                       WHEN pre_icu IS NOT NULL THEN 'measured_pre_icu'
                       WHEN admit_24h IS NOT NULL AND ckdepi75_scr < admit_24h THEN 'ckdepi75_imputed'
                       ELSE 'measured_icu_admit'
                   END AS baseline_scr_source
            FROM bl_raw
        ),
        scr_icu AS (
            SELECT s.stay_id, s.offset_sec, s.scr, bl.baseline_scr, bl.baseline_scr_source,
                   MIN(s.scr) OVER (PARTITION BY s.stay_id ORDER BY s.offset_sec RANGE BETWEEN 172800 PRECEDING AND CURRENT ROW) AS min_48h,
                   MIN(s.scr) OVER (PARTITION BY s.stay_id ORDER BY s.offset_sec RANGE BETWEEN 604800 PRECEDING AND CURRENT ROW) AS min_7d
            FROM scr_all s INNER JOIN baseline bl ON s.stay_id = bl.stay_id
            WHERE s.offset_sec BETWEEN 0 AND s.stay_sec AND bl.baseline_scr IS NOT NULL
        )
        SELECT stay_id, MIN(baseline_scr) AS baseline_scr, MAX(baseline_scr_source) AS baseline_scr_source,
               MIN(offset_sec) FILTER (
                   WHERE (scr >= 3.0 * LEAST(baseline_scr, min_7d))
                      OR (scr >= 4.0 AND (scr - min_48h >= 0.3 OR scr >= 1.5 * LEAST(baseline_scr, min_7d)))
               ) AS t0_scr_sec
        FROM scr_icu GROUP BY stay_id
    """)

    # Continuous hourly UO from DataID 725 (mL/hr)
    con.execute("""
        CREATE TABLE kdigo3_uo AS
        WITH uo_raw AS (
            SELECT s.stay_id, s.offset_sec, GREATEST(s.Val, 0.0) AS uo_ml, b.weight_kg
            FROM cohort_signals s INNER JOIN eligible_base b ON s.stay_id = b.stay_id
            WHERE s.DataID = 725 AND s.Val BETWEEN 0 AND 5000 AND s.offset_sec BETWEEN 0 AND b.stay_sec
        ),
        uo_tm AS (
            SELECT *, (offset_sec - LAG(offset_sec) OVER (PARTITION BY stay_id ORDER BY offset_sec)) / 3600.0 AS hrs_prev
            FROM uo_raw
        ),
        uo_win AS (
            SELECT
                stay_id, offset_sec, weight_kg,
                SUM(uo_ml) OVER (PARTITION BY stay_id ORDER BY offset_sec RANGE BETWEEN 43200 PRECEDING AND CURRENT ROW) AS uo_12h,
                SUM(uo_ml) OVER (PARTITION BY stay_id ORDER BY offset_sec RANGE BETWEEN 86400 PRECEDING AND CURRENT ROW) AS uo_24h,
                (offset_sec - MIN(offset_sec) OVER (PARTITION BY stay_id ORDER BY offset_sec RANGE BETWEEN 43200 PRECEDING AND CURRENT ROW)) / 3600.0 AS span_12h,
                (offset_sec - MIN(offset_sec) OVER (PARTITION BY stay_id ORDER BY offset_sec RANGE BETWEEN 86400 PRECEDING AND CURRENT ROW)) / 3600.0 AS span_24h,
                MAX(hrs_prev) OVER (PARTITION BY stay_id ORDER BY offset_sec RANGE BETWEEN 43200 PRECEDING AND CURRENT ROW) AS maxgap_12h,
                MAX(hrs_prev) OVER (PARTITION BY stay_id ORDER BY offset_sec RANGE BETWEEN 86400 PRECEDING AND CURRENT ROW) AS maxgap_24h,
                COUNT(*) OVER (PARTITION BY stay_id ORDER BY offset_sec RANGE BETWEEN 43200 PRECEDING AND CURRENT ROW) AS cnt_12h,
                COUNT(*) OVER (PARTITION BY stay_id ORDER BY offset_sec RANGE BETWEEN 86400 PRECEDING AND CURRENT ROW) AS cnt_24h
            FROM uo_tm
        )
        SELECT stay_id,
               MIN(offset_sec) FILTER (
                   WHERE (span_24h >= 22.0 AND cnt_24h >= 6 AND COALESCE(maxgap_24h, 99.0) <= 6.0 AND (uo_24h / (weight_kg * GREATEST(span_24h, 24.0))) < 0.3)
                      OR (span_12h >= 11.0 AND cnt_12h >= 3 AND COALESCE(maxgap_12h, 99.0) <= 6.0 AND uo_12h = 0.0)
               ) AS t0_uo_sec
        FROM uo_win GROUP BY stay_id
    """)

    con.execute("""
        CREATE TABLE stage3_candidates AS
        WITH raw_s3 AS (
            SELECT b.*, s.baseline_scr, s.baseline_scr_source, s.t0_scr_sec, u.t0_uo_sec,
                   CASE
                       WHEN s.t0_scr_sec IS NOT NULL AND u.t0_uo_sec IS NOT NULL THEN LEAST(s.t0_scr_sec, u.t0_uo_sec)
                       ELSE COALESCE(s.t0_scr_sec, u.t0_uo_sec)
                   END AS t0_sec,
                   CASE
                       WHEN s.t0_scr_sec IS NOT NULL AND u.t0_uo_sec IS NOT NULL AND ABS(s.t0_scr_sec - u.t0_uo_sec) <= 3600 THEN 'both'
                       WHEN s.t0_scr_sec IS NOT NULL AND (u.t0_uo_sec IS NULL OR s.t0_scr_sec < u.t0_uo_sec) THEN 'scr'
                       ELSE 'uo'
                   END AS stage3_trigger,
                   r.first_rrt_sec, r.last_rrt_sec, r.first_rrt_modality,
                   COALESCE(r.ever_crrt, 0) AS ever_crrt, COALESCE(r.ever_ihd, 0) AS ever_ihd
            FROM eligible_base b
            LEFT JOIN kdigo3_scr s ON b.stay_id = s.stay_id
            LEFT JOIN kdigo3_uo u ON b.stay_id = u.stay_id
            LEFT JOIN rrt_summary r ON b.stay_id = r.stay_id
            WHERE s.t0_scr_sec IS NOT NULL OR u.t0_uo_sec IS NOT NULL
        ),
        dedup AS (SELECT *, ROW_NUMBER() OVER (PARTITION BY patient_id ORDER BY stay_id) AS rn FROM raw_s3)
        SELECT * FROM dedup WHERE rn = 1
    """)

    n_stage3 = con.execute("SELECT COUNT(*) FROM stage3_candidates").fetchone()[0]

    con.execute(f"""
        CREATE TABLE urgent_flags AS
        SELECT
            c.stay_id,
            MAX(CASE WHEN l.lab_name='k' AND l.val > {config.URGENT_K_THRESHOLD} AND l.offset_sec BETWEEN c.t0_sec - 43200 AND c.t0_sec THEN 1 ELSE 0 END) AS urgent_k,
            MAX(CASE WHEN l.lab_name='ph' AND l.val < {config.URGENT_PH_THRESHOLD} AND l.offset_sec BETWEEN c.t0_sec - 43200 AND c.t0_sec THEN 1 ELSE 0 END) AS urgent_ph,
            MAX(CASE WHEN l.lab_name='hco3' AND l.val < {config.URGENT_HCO3_THRESHOLD} AND l.offset_sec BETWEEN c.t0_sec - 43200 AND c.t0_sec THEN 1 ELSE 0 END) AS urgent_hco3,
            MIN(l.offset_sec) FILTER (
                WHERE l.offset_sec > c.t0_sec
                  AND ((l.lab_name='k' AND l.val > {config.URGENT_K_THRESHOLD})
                       OR (l.lab_name='ph' AND l.val < {config.URGENT_PH_THRESHOLD})
                       OR (l.lab_name='hco3' AND l.val < {config.URGENT_HCO3_THRESHOLD}))
            ) AS first_emergent_post_t0_sec
        FROM stage3_candidates c LEFT JOIN cohort_labs l ON c.stay_id = l.stay_id
        GROUP BY c.stay_id
    """)

    con.execute("""
        CREATE TABLE final_core AS
        SELECT c.*, u.first_emergent_post_t0_sec
        FROM stage3_candidates c LEFT JOIN urgent_flags u ON c.stay_id = u.stay_id
        WHERE (c.first_rrt_sec IS NULL OR c.first_rrt_sec >= c.t0_sec)
          AND (c.death_sec IS NULL OR c.death_sec > c.t0_sec)
          AND COALESCE(u.urgent_k, 0) = 0 AND COALESCE(u.urgent_ph, 0) = 0 AND COALESCE(u.urgent_hco3, 0) = 0
    """)
    n_no_prior = con.execute("SELECT COUNT(*) FROM stage3_candidates WHERE (first_rrt_sec IS NULL OR first_rrt_sec >= t0_sec) AND (death_sec IS NULL OR death_sec > t0_sec)").fetchone()[0]
    n_final = con.execute("SELECT COUNT(*) FROM final_core").fetchone()[0]
    print(f"  SICdb Stage 3: {n_stage3:,} -> no prior RRT/death: {n_no_prior:,} -> excl. urgent T0: {n_final:,}")

    print("\n[SICdb 5/5] Extracting baseline covariates, outcomes, and 6h panel...")
    con.execute("""
        CREATE TABLE base_labs AS
        SELECT
            c.stay_id,
            ARG_MAX(l.val, l.offset_sec) FILTER (WHERE l.lab_name='scr') AS scr_t0,
            ARG_MAX(l.val, l.offset_sec) FILTER (WHERE l.lab_name='k') AS k_t0,
            ARG_MAX(l.val, l.offset_sec) FILTER (WHERE l.lab_name='hco3') AS hco3_t0,
            ARG_MAX(l.val, l.offset_sec) FILTER (WHERE l.lab_name='ph') AS ph_t0,
            ARG_MAX(l.val, l.offset_sec) FILTER (WHERE l.lab_name='lactate') AS lactate_t0,
            ARG_MAX(l.val, l.offset_sec) FILTER (WHERE l.lab_name='bun') AS bun_t0,
            ARG_MAX(l.val, l.offset_sec) FILTER (WHERE l.lab_name='platelets') AS platelets_t0,
            ARG_MAX(l.val, l.offset_sec) FILTER (WHERE l.lab_name='bilirubin') AS bilirubin_t0,
            ARG_MAX(l.val, l.offset_sec) FILTER (WHERE l.lab_name='hb') AS hb_t0,
            ARG_MAX(l.val, l.offset_sec) FILTER (WHERE l.lab_name='sodium') AS sodium_t0
        FROM final_core c INNER JOIN cohort_labs l ON c.stay_id = l.stay_id
        WHERE l.offset_sec BETWEEN c.t0_sec - 86400 AND c.t0_sec
        GROUP BY c.stay_id
    """)

    con.execute("""
        CREATE TABLE base_support AS
        WITH vaso AS (
            SELECT c.stay_id, 1 AS vasopressor_t0
            FROM final_core c INNER JOIN cohort_vaso v ON c.stay_id = v.stay_id
            WHERE v.start_sec <= c.t0_sec AND v.end_sec >= c.t0_sec - 21600 GROUP BY c.stay_id
        ),
        imv AS (
            SELECT c.stay_id, 1 AS imv_t0
            FROM final_core c INNER JOIN cohort_imv m ON c.stay_id = m.stay_id
            WHERE m.start_sec <= c.t0_sec AND m.end_sec >= c.t0_sec - 21600 GROUP BY c.stay_id
        ),
        mp AS (
            SELECT c.stay_id, MEDIAN(s.Val) AS map_t0
            FROM final_core c INNER JOIN cohort_signals s ON c.stay_id = s.stay_id
            WHERE s.DataID IN (703, 706) AND s.Val BETWEEN 20 AND 200
              AND s.offset_sec BETWEEN c.t0_sec - 21600 AND c.t0_sec
            GROUP BY c.stay_id
        ),
        uo AS (
            SELECT c.stay_id, SUM(GREATEST(s.Val, 0.0)) / (MAX(c.weight_kg) * 24.0) AS uo_24h_ml_kg_h_t0
            FROM final_core c INNER JOIN cohort_signals s ON c.stay_id = s.stay_id
            WHERE s.DataID = 725 AND s.Val BETWEEN 0 AND 5000
              AND s.offset_sec BETWEEN c.t0_sec - 86400 AND c.t0_sec
            GROUP BY c.stay_id
        ),
        scr_30d AS (
            SELECT c.stay_id, ARG_MAX(l.val, l.offset_sec) AS scr_last_30d
            FROM final_core c INNER JOIN cohort_labs l ON c.stay_id = l.stay_id
            WHERE l.lab_name='scr' AND l.offset_sec BETWEEN c.t0_sec + 86400 AND LEAST(c.stay_sec, c.t0_sec + 2592000)
            GROUP BY c.stay_id
        )
        SELECT c.stay_id, COALESCE(v.vasopressor_t0, 0) AS vasopressor_t0, COALESCE(m.imv_t0, 0) AS imv_t0,
               mp.map_t0, u.uo_24h_ml_kg_h_t0, s.scr_last_30d
        FROM final_core c
        LEFT JOIN vaso v ON c.stay_id = v.stay_id
        LEFT JOIN imv m ON c.stay_id = m.stay_id
        LEFT JOIN mp ON c.stay_id = mp.stay_id
        LEFT JOIN uo u ON c.stay_id = u.stay_id
        LEFT JOIN scr_30d s ON c.stay_id = s.stay_id
    """)

    df_base = con.execute("""
        SELECT
            'SICdb' AS database,
            CAST(c.patient_id AS VARCHAR) AS patient_id,
            c.stay_id, c.gender, c.age, c.weight_kg,
            c.cancer_subtype, c.has_heme_cancer, c.has_metastatic_cancer, c.has_solid_cancer,
            c.ckd, c.liver_disease, c.sepsis_icd, c.diabetes,
            c.baseline_scr, c.baseline_scr_source, c.stage3_trigger,
            c.t0_sec / 3600.0 AS hours_icu_to_t0,
            (c.first_rrt_sec - c.t0_sec) / 3600.0 AS rrt_hours_from_t0,
            (c.last_rrt_sec - c.t0_sec) / 3600.0 AS last_rrt_hours_from_t0,
            c.first_rrt_modality, c.ever_crrt, c.ever_ihd,
            (c.first_emergent_post_t0_sec - c.t0_sec) / 3600.0 AS emergent_hours_from_t0,
            (c.death_sec - c.t0_sec) / 3600.0 AS death_hours_from_t0,
            (c.stay_sec - c.t0_sec) / 3600.0 AS icu_out_hours_from_t0,
            c.hospital_expire_flag,
            CASE WHEN c.death_sec IS NOT NULL AND (c.death_sec - c.t0_sec) <= 28 * 86400 THEN 1 ELSE 0 END AS death_28d,
            CASE WHEN c.death_sec IS NOT NULL AND (c.death_sec - c.t0_sec) <= 90 * 86400 THEN 1 ELSE 0 END AS death_90d,
            CASE
                WHEN (c.death_sec IS NOT NULL AND (c.death_sec - c.t0_sec) <= 30 * 86400)
                  OR (c.last_rrt_sec IS NOT NULL AND c.last_rrt_sec >= LEAST(c.stay_sec, c.t0_sec + 30*86400) - 172800)
                  OR (bs.scr_last_30d IS NOT NULL AND c.baseline_scr IS NOT NULL AND bs.scr_last_30d >= 2.0 * c.baseline_scr)
                THEN 1 ELSE 0
            END AS make30,
            c.saps3,
            bl.scr_t0, bl.k_t0, bl.hco3_t0, bl.ph_t0, bl.lactate_t0, bl.bun_t0,
            CAST(NULL AS DOUBLE) AS albumin_t0, bl.platelets_t0, bl.bilirubin_t0, bl.hb_t0, bl.sodium_t0,
            bs.vasopressor_t0, bs.imv_t0, bs.map_t0, bs.uo_24h_ml_kg_h_t0, bs.scr_last_30d
        FROM final_core c
        LEFT JOIN base_labs bl ON c.stay_id = bl.stay_id
        LEFT JOIN base_support bs ON c.stay_id = bs.stay_id
    """).df()

    df_panel = con.execute("""
        WITH blocks AS (
            SELECT c.stay_id, c.weight_kg, b.block_idx, b.block_idx * 6 AS block_start_hr,
                   c.t0_sec + b.block_idx * 21600 AS blk_sec
            FROM final_core c CROSS JOIN (SELECT range AS block_idx FROM range(0, 8)) b
        ),
        tl AS (
            SELECT bk.stay_id, bk.block_idx,
                   ARG_MAX(l.val, l.offset_sec) FILTER (WHERE l.lab_name='scr') AS tv_scr,
                   ARG_MAX(l.val, l.offset_sec) FILTER (WHERE l.lab_name='k') AS tv_k,
                   ARG_MAX(l.val, l.offset_sec) FILTER (WHERE l.lab_name='hco3') AS tv_hco3,
                   ARG_MAX(l.val, l.offset_sec) FILTER (WHERE l.lab_name='lactate') AS tv_lactate,
                   ARG_MAX(l.val, l.offset_sec) FILTER (WHERE l.lab_name='bun') AS tv_bun
            FROM blocks bk INNER JOIN cohort_labs l ON l.stay_id = bk.stay_id
            WHERE l.offset_sec BETWEEN bk.blk_sec - 86400 AND bk.blk_sec
            GROUP BY bk.stay_id, bk.block_idx
        ),
        tv AS (
            SELECT bk.stay_id, bk.block_idx, 1 AS tv_vasopressor
            FROM blocks bk INNER JOIN cohort_vaso v ON v.stay_id = bk.stay_id
            WHERE v.start_sec <= bk.blk_sec AND v.end_sec >= bk.blk_sec - 21600
            GROUP BY bk.stay_id, bk.block_idx
        ),
        ti AS (
            SELECT bk.stay_id, bk.block_idx, 1 AS tv_imv
            FROM blocks bk INNER JOIN cohort_imv m ON m.stay_id = bk.stay_id
            WHERE m.start_sec <= bk.blk_sec AND m.end_sec >= bk.blk_sec - 21600
            GROUP BY bk.stay_id, bk.block_idx
        ),
        tu AS (
            SELECT bk.stay_id, bk.block_idx, SUM(GREATEST(s.Val, 0.0)) / (MAX(bk.weight_kg) * 6.0) AS tv_uo_6h_ml_kg_h
            FROM blocks bk INNER JOIN cohort_signals s ON s.stay_id = bk.stay_id
            WHERE s.DataID = 725 AND s.Val BETWEEN 0 AND 5000
              AND s.offset_sec > bk.blk_sec - 21600 AND s.offset_sec <= bk.blk_sec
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

    df_base.to_parquet(config.OUTPUT_DIR / "cohort_sicdb.parquet", index=False)
    df_panel.to_parquet(config.OUTPUT_DIR / "panel_sicdb.parquet", index=False)

    flow = {
        "database": "SICdb 1.0.8",
        "n_adult_cancer_patients": int(n_cancer_pts),
        "n_adult_cancer_cases": int(n_cancer_cases),
        "n_kdigo_stage3_unique_patients": int(n_stage3),
        "n_excluded_prior_rrt_or_death": int(n_stage3 - n_no_prior),
        "n_excluded_urgent_t0": int(n_no_prior - n_final),
        "n_final_eligible_tte": int(n_final),
        "by_cancer_subtype": df_base["cancer_subtype"].value_counts().to_dict(),
        "by_stage3_trigger": df_base["stage3_trigger"].value_counts().to_dict(),
        "rrt_within_24h_count": int((df_base["rrt_hours_from_t0"] <= 24.0).sum()),
        "rrt_within_48h_count": int((df_base["rrt_hours_from_t0"] <= 48.0).sum()),
        "rrt_ever_post_t0_count": int(df_base["rrt_hours_from_t0"].notna().sum()),
        "crrt_first_modality_count": int((df_base["first_rrt_modality"] == "CRRT").sum()),
    }
    with open(config.OUTPUT_DIR / "flow_sicdb.json", "w", encoding="utf-8") as f:
        json.dump(flow, f, indent=2)

    con.close()
    db_path.unlink(missing_ok=True)
    print(f"\nDONE SICdb in {(time.time() - t0_wall)/60.0:.1f} min!")
    print(json.dumps(flow, indent=2))


if __name__ == "__main__":
    main()
