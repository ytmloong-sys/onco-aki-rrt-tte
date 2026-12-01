# Early Versus Watchful-Waiting Renal Replacement Therapy in Critically Ill Patients With Malignancy and Severe Acute Kidney Injury

**Reproducible Analysis Code for the Transatlantic Multi-Database Target Trial Emulation**

This repository contains the complete, openly auditable DuckDB data extraction, cross-database harmonization, Tilted Clone-Censor-Weight Overlap Weighting (CCW-OW), heterogeneity-of-treatment-effect (HTE), unsupervised laboratory subphenotyping, initial modality (CRRT vs. IHD), and sensitivity analysis pipeline across four public ICU cohorts spanning **161 US and European hospitals** (*N* = 40,630 screened cancer ICU patients; *N* = 3,683 target trial eligible):

1. **MIMIC-IV v3.1** & **MIMIC-IV-Note v2.2** (Boston, MA, USA)
2. **eICU Collaborative Research Database (eICU-CRD) v2.0** (158 US hospitals)
3. **Northwestern ICU (NWICU) v0.1.0** (Chicago, IL, USA)
4. **Salzburg Intensive Care Database (SICdb) v1.0.8** (Salzburg, Austria, Europe)

> **PhysioNet Data Governance & Privacy Notice:** In strict compliance with PhysioNet Data Use Agreements (DUAs), **no raw database files (`.csv.gz`), no derived patient-level tables (`.parquet`), and no protected health information (PHI)** are included in this repository. All analyses are reproduced locally from credentialed PhysioNet downloads.

---

## Methodological Highlights

- **Target Trial Protocol:** Harmonized STARRT-AKI/AKIKI-aligned eligibility (adult malignancy ICU patients developing KDIGO 2012 stage 3 AKI with race-free 2021 CKD-EPI baseline fallback and strict continuous-charting urine output rules, excluding ESKD, prior RRT, and urgent *T*₀ indications: K⁺ > 6.0 mmol/L, pH < 7.15, HCO₃⁻ < 12.0 mmol/L).
- **Tilted Clone-Censor-Weight Overlap Weighting (CCW-OW):** Eliminates immortal time bias via cloning at exact *T*₀ and prevents positivity collapse via overlap tilting (`h(X) = e(X)[1 − e(X)]`) combined with lagged 6-hour discrete-time IPCW across 22 harmonized covariates.
- **Multi-Continent & Clinical Confounding Validation:** Includes one-stage pooled IPD (1,000-resample patient-level bootstrap), two-stage DerSimonian–Laird random-effects meta-analysis, dual-cohort Full-Code verification (MIMIC-IV + eICU-CRD), clinical-note active malignancy & WLST phenotyping (`MIMIC-IV-Note`), pure continuous-laboratory Gaussian mixture subphenotyping, overlap-weighted initial CRRT vs. IHD modality comparison, and VanderWeele E-values.

---

## Repository Structure

| Script | Purpose |
|---|---|
| `config.py` | Central paths (via environment variables or local config), DuckDB resources, and Target Trial protocol thresholds |
| `01_extract_cohort_duckdb.py` | MIMIC-IV v3.1 DuckDB extraction (KDIGO stage 3 *T*₀, 365-day baseline SCr + 2021 CKD-EPI, strict UO, RRT, 6h panel) |
| `02_run_tte_ccw.py` | Single-center MIMIC-IV Tilted CCW-OW, ATT, and subgroup discovery analysis |
| `03_generate_isicem_abstract.py` | Character-audited ISICEM 2027 discovery abstract builder |
| `04_build_isicem_submission_package.py` | ISICEM 2027 300-DPI JPG figure and submission text generator |
| `05_enrich_mimic_goc_notes.py` | MIMIC-IV structured Code Status (`223758`/`228687`/`229784`), 90-day antineoplastic Rx, and `MIMIC-IV-Note` discharge NLP |
| `06_extract_eicu.py` | eICU-CRD v2.0 harmonized DuckDB extraction across 158 eligible US hospitals (incl. `carePlanGeneral` Code Status) |
| `07_extract_nwicu.py` | NWICU v0.1.0 harmonized DuckDB extraction (SCr stage 3, CRRT + IHD, Ounces-to-kg conversion, `dod` registry) |
| `08_extract_sicdb.py` | SICdb v1.0.8 European harmonized DuckDB extraction (g-to-kg, Urea-to-BUN, hourly CRRT & UO signals, `OffsetOfDeath`) |
| `09_run_transatlantic_analysis.py` | Master transatlantic causal analysis (pooled IPD, 2-stage RE meta-analysis, HTE, CRRT vs. IHD, 16 sensitivity specifications) |
| `10_build_icm_figures_and_tables.py` | Pure continuous-lab GMM subphenotyping, VanderWeele E-values, and 300-DPI manuscript figures |
| `11_polish_figures.py` | Final publication typography polish for Figures 2, 4, and conference sub-analysis figure |
| `13_build_graphical_abstract.py` | Publication-grade 300-DPI 3-panel Graphical Abstract generator (PNG, JPG, and RGB LZW TIFF) |
| `12_export_tiff_figures.py` | Legacy 300-DPI TIFF converter |
| `14_build_icm_compliant_figures.py` | *Intensive Care Medicine*-compliant vector EPS + 600-DPI RGB LZW TIFF artwork generator (`Fig1`–`Fig3`, `ESM_Fig1`–`ESM_Fig2`, `Graphical_Abstract`) |
| `run_all.py` | End-to-end pipeline runner |

---

## Quick Start & Reproduction

### 1. Obtain Credentialed Datasets
Apply for credentialed access and download the original `.csv.gz` archives from [PhysioNet](https://physionet.org):
- [MIMIC-IV v3.1](https://physionet.org/content/mimiciv/3.1/) & [MIMIC-IV-Note v2.2](https://physionet.org/content/mimic-iv-note/2.2/)
- [eICU-CRD v2.0](https://physionet.org/content/eicu-crd/2.0/)
- [NWICU v0.1.0](https://physionet.org/content/nwicu/0.1.0/)
- [SICdb v1.0.8](https://physionet.org/content/sicdb/1.0.8/)

### 2. Install Python Dependencies
Developed and tested with Python 3.14 (DuckDB 2.0.1, pandas 2.3.3, scikit-learn 1.9.1):
```bash
pip install -r requirements.txt
```

### 3. Configure Database Paths
Export environment variables (or edit `config.py` directly):
```bash
export MIMIC_IV_DIR="/path/to/mimic-iv-3.1"
export MIMIC_IV_NOTE_PATH="/path/to/mimic-iv-note/2.2/note/discharge.csv.gz"
export EICU_DIR="/path/to/eicu-crd-2.0"  # directory containing patient.csv.gz, diagnosis.csv.gz, etc.
export NWICU_DIR="/path/to/nwicu-0.1.0/data"
export SICDB_DIR="/path/to/sicdb-1.0.8"
```

### 4. Run the Full Transatlantic Pipeline
```bash
python run_all.py
```
All derived tables, summary JSONs, and ICM-compliant vector EPS and 600-DPI RGB LZW TIFF figures will be written locally into `outputs/` (which is strictly excluded from version control via `.gitignore`).

---

## License

Released under the [MIT License](LICENSE).
