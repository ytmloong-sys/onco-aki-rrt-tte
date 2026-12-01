"""
End-to-end runner for the Transatlantic Onco-AKI Target Trial Emulation Pipeline.

Prerequisites:
  1. Download credentialed PhysioNet databases (MIMIC-IV v3.1, MIMIC-IV-Note v2.2,
     eICU-CRD v2.0, NWICU v0.1.0, SICdb v1.0.8).
  2. Configure database paths in config.py or via environment variables.
  3. Install dependencies: pip install -r requirements.txt
"""
import subprocess
import sys
from pathlib import Path

TRANSATLANTIC_PIPELINE = [
    "01_extract_cohort_duckdb.py",
    "02_run_tte_ccw.py",
    "05_enrich_mimic_goc_notes.py",
    "06_extract_eicu.py",
    "07_extract_nwicu.py",
    "08_extract_sicdb.py",
    "09_run_transatlantic_analysis.py",
    "10_build_icm_figures_and_tables.py",
    "11_polish_figures.py",
    "13_build_graphical_abstract.py",
    "14_build_icm_compliant_figures.py",
]


def main():
    root = Path(__file__).resolve().parent
    for script in TRANSATLANTIC_PIPELINE:
        print(f"\n{'#' * 76}\n# Running {script}\n{'#' * 76}")
        res = subprocess.run([sys.executable, str(root / script)], check=False)
        if res.returncode != 0:
            print(f"\nStopped because {script} exited with code {res.returncode}.")
            sys.exit(res.returncode)
    print("\nALL TRANSATLANTIC PIPELINE STEPS COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
