# onco-aki-rrt-tte

Reproducible Python/DuckDB analysis scripts accompanying our manuscript submitted to *Intensive Care Medicine*.

> **Data Governance Notice:** In compliance with PhysioNet Data Use Agreements (DUAs), no raw database files (`.csv.gz`), derived patient-level tables (`.parquet`), or protected health information (PHI) are included in this repository. All analyses are executed locally using credentialed datasets obtained directly from [PhysioNet](https://physionet.org).

---

## Requirements

Developed and tested on Python 3.14. Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Setup

1. Obtain credentialed access and download the required source datasets from [PhysioNet](https://physionet.org):
   - MIMIC-IV v3.1 & MIMIC-IV-Note v2.2
   - eICU-CRD v2.0
   - NWICU v0.1.0
   - SICdb v1.0.8

2. Configure local dataset paths via environment variables (or edit `config.py` directly):

```bash
export MIMIC_IV_DIR="/path/to/mimic-iv-3.1"
export MIMIC_IV_NOTE_PATH="/path/to/mimic-iv-note/2.2/note/discharge.csv.gz"
export EICU_DIR="/path/to/eicu-crd-2.0"
export NWICU_DIR="/path/to/nwicu-0.1.0/data"
export SICDB_DIR="/path/to/sicdb-1.0.8"
```

---

## Usage

Run the full extraction, modeling, and figure-generation pipeline:

```bash
python run_all.py
```

### Pipeline Order

| Script | Stage |
|---|---|
| `config.py` | Path configuration, DuckDB settings, and protocol parameters |
| `01_extract_cohort_duckdb.py` | MIMIC-IV extraction |
| `02_run_tte_ccw.py` | Single-cohort baseline modeling |
| `05_enrich_mimic_goc_notes.py` | MIMIC-IV Code Status, pharmacy, and discharge note extraction |
| `06_extract_eicu.py` | eICU-CRD extraction |
| `07_extract_nwicu.py` | NWICU extraction |
| `08_extract_sicdb.py` | SICdb extraction |
| `09_run_transatlantic_analysis.py` | Multi-database causal analysis and sensitivity models |
| `10_build_icm_figures_and_tables.py` | Subphenotype modeling and summary tables |
| `11_polish_figures.py` | Figure formatting utilities |
| `13_build_graphical_abstract.py` | Graphical abstract builder |
| `14_build_icm_compliant_figures.py` | Vector EPS and 600-DPI TIFF figure export |
| `run_all.py` | End-to-end runner |

Outputs are written locally to `outputs/` (excluded from version control via `.gitignore`).

---

## Citation & License

See [`CITATION.cff`](CITATION.cff) for citation metadata. Released under the [MIT License](LICENSE).
