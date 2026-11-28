"""LAYER 5c - Score the held-out 2014J cohort with the frozen choices (no re-tuning).

This is the only module that opens data/processed/heldout_test.csv
(tests/test_leakage.py checks this). It:
  1. loads the frozen bundle produced by model_selection.select_and_freeze,
  2. scores 2014J with the same score_cohort() used on validation,
  3. runs the same run_all_analyses() used on validation,
  4. writes outputs/test/test_run_record.json with SHA-256 fingerprints of the
     frozen bundle and of settings.toml, so anyone can confirm that the models
     and assumptions used here are byte-identical to those chosen on validation,
  5. writes a clearly labelled POST-TEST diagnosis table (course-level score
     shifts) that explains results but is never used to change anything.
Nothing computed here feeds back into any choice. Re-running it gives the same
numbers because every step is deterministic.
"""

import json

import joblib
import pandas as pd

from .analyses import run_all_analyses
from .data_download import sha256_of
from .paths import (CONFIG_FILE, DEVELOPMENT_FILE, FROZEN_CHOICES_FILE, FROZEN_MODELS_FILE, HELDOUT_FILE,
                    TEST_DIR, ensure_output_folders)
from .scoring import score_cohort
from .settings import load_settings


def course_shift_diagnosis(heldout: pd.DataFrame, scored: pd.DataFrame) -> pd.DataFrame:
    """POST-TEST DIAGNOSIS (explains results; changes nothing).

    Compares, course by course, how early assessment scores look in training
    presentations versus 2014J, and how well the top-risk calls landed. Used to
    explain why the frozen classifier's top risk band was less precise in 2014J.
    """
    development = pd.read_csv(DEVELOPMENT_FILE)
    train = development.loc[development["split"] == "train"]
    rows = []
    for label, frame, risk in [("train", train, None), ("test_2014J", heldout.reset_index(drop=True), scored["risk"])]:
        for module, part in frame.groupby("code_module"):
            scores = part["score_mean"]
            row = {
                "cohort": label,
                "code_module": module,
                "n": int(len(part)),
                "share_with_score": float(scores.notna().mean()),
                "median_score": float(scores.median()) if scores.notna().any() else float("nan"),
                "share_score_below_10": float((scores < 10).sum() / max(1, scores.notna().sum())),
                "share_score_100": float((scores == 100).sum() / max(1, scores.notna().sum())),
                "adverse_rate": float(part["adverse"].mean()),
            }
            if risk is not None:
                top = (risk.loc[part.index] > 0.8).to_numpy()
                row["n_risk_above_0_8"] = int(top.sum())
                row["adverse_rate_risk_above_0_8"] = float(part["adverse"].to_numpy()[top].mean()) if top.any() else float("nan")
            rows.append(row)
    return pd.DataFrame(rows)


def run_final_test() -> dict:
    """Score 2014J with the frozen bundle (refuses if its hash or settings changed) and write every test result."""
    ensure_output_folders()
    if not FROZEN_MODELS_FILE.is_file():
        raise FileNotFoundError("No frozen models. Run `just run-baseline` (fit + select on validation) first.")

    # Guard: the bundle and settings must be exactly the ones frozen on validation.
    frozen = json.loads(FROZEN_CHOICES_FILE.read_text(encoding="utf-8"))
    if sha256_of(FROZEN_MODELS_FILE) != frozen["frozen_models_sha256"]:
        raise ValueError("Frozen models changed after selection; re-run selection on validation first")
    if sha256_of(CONFIG_FILE) != frozen["settings_sha256"]:
        raise ValueError("settings.toml changed after selection; re-run selection on validation first")

    settings = load_settings()
    bundle = joblib.load(FROZEN_MODELS_FILE)
    heldout = pd.read_csv(HELDOUT_FILE)
    if set(heldout["code_presentation"]) != {settings["data"]["test_presentation"]}:
        raise ValueError("Held-out file contains an unexpected presentation")

    scored = score_cohort(bundle, heldout, settings)
    headline = run_all_analyses(scored, bundle, settings, TEST_DIR)
    course_shift_diagnosis(heldout, scored).to_csv(TEST_DIR / "post_test_course_shift_diagnosis.csv", index=False)

    record = {
        "cohort": settings["data"]["test_presentation"],
        "rows_scored": int(len(scored)),
        "frozen_choices": json.loads(FROZEN_CHOICES_FILE.read_text(encoding="utf-8")),
        "frozen_models_sha256": sha256_of(FROZEN_MODELS_FILE),
        "settings_sha256": sha256_of(CONFIG_FILE),
        "note": "No model, threshold, quota or assumption was changed after this cohort was scored.",
    }
    (TEST_DIR / "test_run_record.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return headline
