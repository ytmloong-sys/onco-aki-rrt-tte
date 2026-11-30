"""
Configuration for the Transatlantic Onco-AKI Target Trial Emulation Pipeline.

Set local paths to your credentialed PhysioNet database directories either by:
  1. Exporting environment variables (MIMIC_IV_DIR, MIMIC_IV_NOTE_PATH, EICU_DIR,
     NWICU_DIR, SICDB_DIR), OR
  2. Editing the default fallback paths below.

NOTE: Raw patient-level files (.csv.gz) and derived cohort tables (.parquet)
are strictly excluded from this repository in compliance with PhysioNet Data
Use Agreements (DUAs).
"""
import os
from pathlib import Path

# ==============================================================================
# 1. Local PhysioNet Database Paths (Edit or set via environment variables)
# ==============================================================================
MIMIC_IV_DIR = Path(os.environ.get("MIMIC_IV_DIR", "/path/to/mimic-iv-3.1"))
MIMIC_IV_NOTE_PATH = Path(
    os.environ.get(
        "MIMIC_IV_NOTE_PATH",
        "/path/to/mimic-iv-note/2.2/note/discharge.csv.gz",
    )
)
EICU_DIR = Path(os.environ.get("EICU_DIR", "/path/to/eicu-crd-2.0"))
NWICU_DIR = Path(os.environ.get("NWICU_DIR", "/path/to/nwicu-0.1.0/data"))
SICDB_DIR = Path(os.environ.get("SICDB_DIR", "/path/to/sicdb-1.0.8"))

# Output directory (created locally; strictly gitignored)
PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==============================================================================
# 2. DuckDB Resource Settings (Tune for your workstation RAM / CPU cores)
# ==============================================================================
DUCKDB_MEMORY_LIMIT = os.environ.get("DUCKDB_MEMORY_LIMIT", "8GB")
DUCKDB_THREADS = int(os.environ.get("DUCKDB_THREADS", "4"))

# ==============================================================================
# 3. Target Trial Protocol Parameters (STARRT-AKI / AKIKI aligned)
# ==============================================================================
MIN_AGE = 18
GRACE_HOURS = 24.0            # Primary grace period: Early RRT <= 24h vs Watchful-Waiting
SENSITIVITY_GRACE_HOURS = [12.0, 48.0]

# Immediate urgent RRT indications (excluded if present at T0; allowed as protocolized rescue in Arm B)
URGENT_K_THRESHOLD = 6.0      # Potassium > 6.0 mmol/L
URGENT_PH_THRESHOLD = 7.15    # Arterial/venous blood gas pH < 7.15
URGENT_HCO3_THRESHOLD = 12.0  # Serum bicarbonate < 12.0 mmol/L

# IPCW & Bootstrap Parameters
WEIGHT_TRUNC_QUANTILES = (0.01, 0.99)
BOOTSTRAP_N = 1000            # 1,000 resamples for publication-grade CIs
RANDOM_SEED = 2027

# Follow-up horizons (days from Time Zero T0)
PRIMARY_DAY = 28
SECONDARY_DAY = 90
