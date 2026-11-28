"""Apply the frozen warning layers to one cohort (validation or test).

This is the single place where every per-learner score is produced, so the
validation analyses and the held-out test scoring use exactly the same code.
No outcome column is read here; outcomes are only copied through so later
steps can evaluate the decisions.
"""

import numpy as np
import pandas as pd

from .warning_layers import adverse_risk, assessment_flags, class_probabilities, rule_priority

PASS_THROUGH = [
    "id_student", "code_module", "code_presentation", "gender", "age_band", "disability",
    "imd_band", "returning_learner", "num_of_prev_attempts", "registration_day",
    "score_mean", "assessments_missed", "early_clicks_log", "recent_clicks_log",
    "active_days", "days_since_active", "activity_drop",
    "outcome", "adverse",
]


def score_cohort(bundle: dict, rows: pd.DataFrame, settings: dict) -> pd.DataFrame:
    """Return one row per learner with every layer's score and flag."""
    scored = rows[PASS_THROUGH].copy().reset_index(drop=True)
    rows = rows.reset_index(drop=True)

    # Layer A - the frozen classifier.
    probabilities = class_probabilities(bundle["classifier"], rows)
    scored["p_success"] = probabilities["Success"].to_numpy()
    scored["p_fail"] = probabilities["Fail"].to_numpy()
    scored["p_withdrawn"] = probabilities["Withdrawn"].to_numpy()
    scored["risk"] = 1.0 - scored["p_success"]
    scored["unseen_module"] = (~scored["code_module"].isin(bundle["training_modules"])).astype(int)

    # Risk interval from the bootstrap ensemble (uncertainty-aware decisioning).
    low_q, high_q = settings["classifier"]["uncertainty_interval"]
    ensemble_risk = np.column_stack([adverse_risk(model, rows) for model in bundle["ensemble"]])
    scored["risk_low"] = np.quantile(ensemble_risk, low_q, axis=1)
    scored["risk_high"] = np.quantile(ensemble_risk, high_q, axis=1)

    # Layer B - engagement outlier detector.
    scored["detector_pct"] = bundle["detector"].percentile(rows)
    scored["detector_flag"] = bundle["detector"].flags(rows)

    # Layer C - behaviour-change detector.
    scored["change_pct"] = bundle["change_detector"].percentile(rows)
    scored["change_flag"] = bundle["change_detector"].flags(rows)

    # Layer D - assessment rule, and the model-free baseline ranking.
    scored["assessment_flag"] = assessment_flags(rows)
    scored["rule_priority"] = rule_priority(rows)
    return scored
