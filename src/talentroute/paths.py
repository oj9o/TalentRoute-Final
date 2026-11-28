"""Every folder and file location used by the project, in one place.

All paths are relative to the project root, so the code runs on any machine
(no absolute paths). The held-out test file has its own constant so that a
test in tests/test_leakage.py can check that only final_test.py opens it.
"""

from pathlib import Path

# Project root = two levels above this file (src/talentroute/paths.py).
ROOT = Path(__file__).resolve().parents[2]

CONFIG_FILE = ROOT / "configs" / "settings.toml"

RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

# Development data = training (2013B, 2013J) + validation (2014B).
DEVELOPMENT_FILE = PROCESSED_DIR / "development.csv"
# Held-out test data = 2014J. Written by data_prepare, read ONLY by final_test.
HELDOUT_FILE = PROCESSED_DIR / "heldout_test.csv"
# Training rows (2013B, 2013J) removed by the identity purge (rule R7). Kept aside
# only for the robustness check; never used to fit or choose the frozen models.
PURGED_TRAIN_FILE = PROCESSED_DIR / "purged_training_rows.csv"

OUTPUTS_DIR = ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
VALIDATION_DIR = OUTPUTS_DIR / "validation"
TEST_DIR = OUTPUTS_DIR / "test"
MODELS_DIR = OUTPUTS_DIR / "models"
CHECKS_DIR = OUTPUTS_DIR / "checks"       # validation-only robustness check

FROZEN_MODELS_FILE = MODELS_DIR / "frozen_models.joblib"
FROZEN_CHOICES_FILE = MODELS_DIR / "frozen_choices.json"


def ensure_output_folders() -> None:
    """Create every output folder if it does not exist yet."""
    for folder in [PROCESSED_DIR, OUTPUTS_DIR, FIGURES_DIR, VALIDATION_DIR, TEST_DIR, MODELS_DIR, CHECKS_DIR]:
        folder.mkdir(parents=True, exist_ok=True)
