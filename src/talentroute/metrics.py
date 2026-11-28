"""LAYER 5a - How good are the predictions, and how good are the decisions?

ML metrics (Classification family)
  PRIMARY: adverse average precision (AP, "PR-AUC"). The team can contact only
  a short list, so what matters is how well the top of the ranking is filled
  with learners who really go on to Fail/Withdraw. Compare it with the adverse
  rate (the AP of a random ranking).
  Also: ROC-AUC, Brier score (are probabilities honest?), log loss and
  macro-F1 over the three outcomes, and AP for Fail and Withdrawn separately.

Decision metrics (scored on the outcomes that ACTUALLY happened)
  PRIMARY: learners helped per 1,000 eligible learners
      = 1000/n x (call_effect  x number of called learners who really went on to Fail/Withdraw
                + alert_effect x number of alerted learners who really went on to Fail/Withdraw)
    The effects are stated assumptions (settings.toml). The model's own scores
    are never used here, which avoids the circularity of judging a ranking by
    the same score that produced it.
  Also: adverse coverage (share of real Fail/Withdraw learners who got any
  action), call/alert precision, wasted minutes (time spent on learners who
  succeeded anyway), Fail and Withdrawn coverage separately.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, log_loss, roc_auc_score

from .decision import ALERT, CALL

OUTCOME_CLASSES = ["Success", "Fail", "Withdrawn"]


# =============================================================================
# ML metrics
# =============================================================================
def ml_metrics(outcome: pd.Series, probabilities: pd.DataFrame) -> dict:
    """Score three-class probabilities against the real outcomes."""
    outcome = np.asarray(outcome)
    adverse = (outcome != "Success").astype(int)
    risk = 1.0 - probabilities["Success"].to_numpy()
    predicted_class = probabilities[OUTCOME_CLASSES].to_numpy().argmax(axis=1)
    return {
        "n": int(len(outcome)),
        "adverse_rate": float(adverse.mean()),
        "adverse_ap": float(average_precision_score(adverse, risk)),
        "adverse_roc_auc": float(roc_auc_score(adverse, risk)),
        "adverse_brier": float(brier_score_loss(adverse, risk)),
        "fail_ap": float(average_precision_score(outcome == "Fail", probabilities["Fail"])),
        "withdrawn_ap": float(average_precision_score(outcome == "Withdrawn", probabilities["Withdrawn"])),
        # log_loss expects probability columns in alphabetical label order.
        "log_loss": float(log_loss(outcome, probabilities[sorted(OUTCOME_CLASSES)].to_numpy(), labels=sorted(OUTCOME_CLASSES))),
        "macro_f1": float(f1_score(outcome, np.array(OUTCOME_CLASSES)[predicted_class], average="macro")),
    }


def score_metrics(adverse: np.ndarray, score: np.ndarray) -> dict:
    """AP and ROC-AUC of any warning score (used for detectors and the rule)."""
    return {
        "adverse_ap": float(average_precision_score(adverse, score)),
        "adverse_roc_auc": float(roc_auc_score(adverse, score)),
    }


# =============================================================================
# Decision metrics
# =============================================================================
def decision_metrics(actions: np.ndarray, outcome: pd.Series, settings: dict) -> dict:
    """Summarise one set of actions against the outcomes that actually happened."""
    outcome = np.asarray(outcome)
    adverse = outcome != "Success"
    called = actions == CALL
    alerted = actions == ALERT
    acted = called | alerted
    effects = settings["effects"]
    budget = settings["budget"]

    helped = effects["call_effect"] * np.sum(called & adverse) + effects["alert_effect"] * np.sum(alerted & adverse)
    wasted = budget["call_minutes"] * np.sum(called & ~adverse) + budget["alert_minutes"] * np.sum(alerted & ~adverse)

    def share(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
        """Share of `mask_b` rows that are also in `mask_a` (NaN if `mask_b` is empty)."""
        return float(np.sum(mask_a & mask_b) / np.sum(mask_b)) if np.sum(mask_b) else float("nan")

    return {
        "n": int(len(outcome)),
        "calls": int(called.sum()),
        "alerts": int(alerted.sum()),
        "minutes_used": float(budget["call_minutes"] * called.sum() + budget["alert_minutes"] * alerted.sum()),
        "helped_per_1000": float(1000 * helped / len(outcome)),
        "adverse_coverage": share(acted, adverse),
        "call_coverage": share(called, adverse),
        "fail_coverage": share(acted, outcome == "Fail"),
        "withdrawn_coverage": share(acted, outcome == "Withdrawn"),
        "call_precision": share(adverse, called),
        "alert_precision": share(adverse, alerted),
        "wasted_minutes_share": float(wasted / max(1.0, budget["call_minutes"] * called.sum() + budget["alert_minutes"] * alerted.sum())),
        "missed_adverse": int(np.sum(adverse & ~acted)),
    }


# =============================================================================
# Uncertainty of a difference between two policies
# =============================================================================
def paired_bootstrap(
    student_ids: np.ndarray, outcome: pd.Series, actions_a: np.ndarray, actions_b: np.ndarray,
    settings: dict, repeats: int, seed: int,
) -> dict:
    """95% interval for (policy A - policy B) on helped_per_1000 and adverse coverage.

    Resampling is by STUDENT (a student may have several enrolments), so rows
    of the same person always move together. Actions stay fixed: we ask how
    sure we are about the difference on this cohort, not how the plan would change.
    """
    outcome = np.asarray(outcome)
    adverse = (outcome != "Success").astype(int)
    effects = settings["effects"]

    def helped(actions: np.ndarray) -> np.ndarray:
        """Per-row expected benefit: assumed effect of the action, counted only for real adverse learners."""
        return adverse * np.where(actions == CALL, effects["call_effect"], np.where(actions == ALERT, effects["alert_effect"], 0.0))

    per_row = pd.DataFrame({
        "student": student_ids,
        "rows": 1,
        "adverse": adverse,
        "helped_diff": helped(actions_a) - helped(actions_b),
        "covered_diff": adverse * ((actions_a > 0).astype(int) - (actions_b > 0).astype(int)),
    })
    per_student = per_row.groupby("student").sum()
    totals = per_student.to_numpy()
    columns = list(per_student.columns)

    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(repeats):
        sample = totals[rng.integers(0, len(totals), len(totals))].sum(axis=0)
        n_rows = sample[columns.index("rows")]
        n_adverse = sample[columns.index("adverse")]
        draws.append([
            1000 * sample[columns.index("helped_diff")] / n_rows,
            sample[columns.index("covered_diff")] / n_adverse,
        ])
    draws = np.array(draws)
    point_helped = 1000 * per_row["helped_diff"].sum() / len(per_row)
    point_coverage = per_row["covered_diff"].sum() / per_row["adverse"].sum()
    low, high = np.quantile(draws, [0.025, 0.975], axis=0)
    return {
        "helped_per_1000_diff": float(point_helped),
        "helped_ci_low": float(low[0]),
        "helped_ci_high": float(high[0]),
        "coverage_diff": float(point_coverage),
        "coverage_ci_low": float(low[1]),
        "coverage_ci_high": float(high[1]),
    }
