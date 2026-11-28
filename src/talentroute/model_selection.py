"""LAYER 3b - Fit on TRAINING, choose on VALIDATION, then FREEZE.

Only rows with split == "train" are used to fit anything. Rows with
split == "validation" are used only to apply the pre-declared choice rules in
settings.toml. The held-out test file is never opened here.

Choices made (and written to outputs/models/frozen_choices.json):
  1. Classifier   - highest validation adverse AP; a simpler candidate within
                    `tie_margin` wins (candidates are listed simplest first).
  2. Detector     - Isolation Forest vs z-score rule, higher validation AP wins.
  3. Reconciliation quota - share of alert seats for detector-only learners,
                    highest validation helped_per_1000 wins, ties -> smaller quota.
  4. Uncertainty ensemble - bootstrap refits of the chosen classifier on
                    training students, used for the risk interval. No choice
                    is made from them.
After freezing, the same objects are reused unchanged for validation analyses
and the held-out test scoring.
"""

import json

import joblib
import numpy as np
import pandas as pd

from .decision import choose_plan, fill_plan, fill_plan_with_reconciliation
from .data_download import sha256_of
from .metrics import decision_metrics, ml_metrics, score_metrics
from .paths import CONFIG_FILE, DEVELOPMENT_FILE, FROZEN_CHOICES_FILE, FROZEN_MODELS_FILE, VALIDATION_DIR, ensure_output_folders
from .scoring import score_cohort
from .settings import load_settings
from .warning_layers import ChangeDetector, EngagementDetector, class_probabilities, make_classifier


def load_development() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train rows, validation rows) from the development file."""
    development = pd.read_csv(DEVELOPMENT_FILE)
    train = development.loc[development["split"] == "train"].reset_index(drop=True)
    validation = development.loc[development["split"] == "validation"].reset_index(drop=True)
    return train, validation


# =============================================================================
# 1. Classifier
# =============================================================================
def select_classifier(train: pd.DataFrame, validation: pd.DataFrame, settings: dict) -> tuple[str, dict, pd.DataFrame]:
    """Fit every candidate on training rows and apply the pre-declared rule."""
    seed = settings["project"]["seed"]
    fitted, rows = {}, []
    for name in settings["classifier"]["candidates"]:
        model = make_classifier(name, settings, seed).fit(train, train["outcome"])
        fitted[name] = model
        rows.append({"model": name, **ml_metrics(validation["outcome"], class_probabilities(model, validation))})
    table = pd.DataFrame(rows)

    best_ap = table["adverse_ap"].max()
    margin = settings["classifier"]["tie_margin"]
    # First (simplest) candidate whose AP is within the margin of the best.
    chosen = table.loc[table["adverse_ap"] >= best_ap - margin, "model"].iloc[0]
    table["chosen"] = table["model"] == chosen
    return chosen, fitted, table


# =============================================================================
# 2. Detectors
# =============================================================================
def select_detector(train: pd.DataFrame, validation: pd.DataFrame, settings: dict) -> tuple[EngagementDetector, pd.DataFrame]:
    """Fit both engagement detectors on training rows; keep the higher validation AP."""
    seed = settings["project"]["seed"]
    adverse = validation["adverse"].to_numpy()
    detectors, rows = {}, []
    for kind in settings["detector"]["candidates"]:
        detector = EngagementDetector(kind, settings, seed).fit(train)
        detectors[kind] = detector
        flags = detector.flags(validation)
        rows.append({
            "detector": kind,
            **score_metrics(adverse, detector.percentile(validation)),
            "flag_rate": float(flags.mean()),
            "flag_precision": float(adverse[flags].mean()) if flags.any() else float("nan"),
        })
    table = pd.DataFrame(rows)
    chosen = table.sort_values("adverse_ap", ascending=False, kind="stable")["detector"].iloc[0]
    table["chosen"] = table["detector"] == chosen
    return detectors[chosen], table


# =============================================================================
# 3. Uncertainty ensemble
# =============================================================================
def fit_uncertainty_ensemble(train: pd.DataFrame, model_name: str, settings: dict) -> list:
    """Refit the chosen classifier on bootstrap samples of TRAINING students."""
    seed = settings["project"]["seed"]
    rng = np.random.default_rng(seed)
    students = train["id_student"].unique()
    rows_of = train.groupby("id_student").indices
    ensemble = []
    for i in range(settings["classifier"]["uncertainty_models"]):
        picked = rng.choice(students, size=len(students), replace=True)
        sample = train.iloc[np.concatenate([rows_of[s] for s in picked])]
        ensemble.append(make_classifier(model_name, settings, seed + i + 1).fit(sample, sample["outcome"]))
    return ensemble


# =============================================================================
# 4. Reconciliation quota
# =============================================================================
def select_quota(scored: pd.DataFrame, settings: dict) -> tuple[float, pd.DataFrame]:
    """Try each pre-declared quota on validation; keep the best (ties -> smaller)."""
    plan = choose_plan(scored["risk"].to_numpy(), settings["budget"], settings["effects"])
    rows = []
    for quota in settings["reconciliation"]["quota_grid"]:
        if quota == 0:
            actions = fill_plan(scored["risk"].to_numpy(), plan)
        else:
            actions = fill_plan_with_reconciliation(
                scored["risk"].to_numpy(), scored["detector_flag"].to_numpy(),
                scored["detector_pct"].to_numpy(), plan, quota,
            )
        rows.append({"quota": quota, **decision_metrics(actions, scored["outcome"], settings)})
    table = pd.DataFrame(rows)

    best = table["helped_per_1000"].max()
    chosen = float(table.loc[table["helped_per_1000"] >= best - 1e-9, "quota"].min())
    table["chosen"] = table["quota"] == chosen
    return chosen, table


# =============================================================================
# Orchestration
# =============================================================================
def select_and_freeze() -> dict:
    """Run choices 1-4 on development data and save the frozen bundle."""
    ensure_output_folders()
    settings = load_settings()
    train, validation = load_development()

    model_name, fitted, model_table = select_classifier(train, validation, settings)
    detector, detector_table = select_detector(train, validation, settings)
    change_detector = ChangeDetector(settings).fit(train)
    ensemble = fit_uncertainty_ensemble(train, model_name, settings)

    bundle = {
        "classifier_name": model_name,
        "classifier": fitted[model_name],
        "training_modules": sorted(train["code_module"].unique().tolist()),
        "detector": detector,
        "change_detector": change_detector,
        "ensemble": ensemble,
    }
    scored = score_cohort(bundle, validation, settings)
    quota, quota_table = select_quota(scored, settings)
    bundle["reconciliation_quota"] = quota

    model_table.to_csv(VALIDATION_DIR / "selection_classifier.csv", index=False)
    detector_table.to_csv(VALIDATION_DIR / "selection_detector.csv", index=False)
    quota_table.to_csv(VALIDATION_DIR / "selection_reconciliation_quota.csv", index=False)

    joblib.dump(bundle, FROZEN_MODELS_FILE)
    choices = {
        "classifier": model_name,
        "detector": detector.kind,
        "reconciliation_quota": quota,
        "uncertainty_models": len(ensemble),
        "fitted_on": "train split only (2013B, 2013J)",
        "chosen_on": "validation split only (2014B), using the pre-declared rules in settings.toml",
        "test_split_used": False,
        "frozen_models_sha256": sha256_of(FROZEN_MODELS_FILE),
        "settings_sha256": sha256_of(CONFIG_FILE),
    }
    FROZEN_CHOICES_FILE.write_text(json.dumps(choices, indent=2), encoding="utf-8")
    return choices
