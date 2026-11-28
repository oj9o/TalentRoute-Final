"""Decision Simulator (the working artifact promised in the proposal).

A team lead chooses a staff budget; the simulator re-plans calls vs alerts and
prints the resulting worklist for the 2014B validation cohort: risk, risk
interval, action and plain-language reasons. Student IDs are replaced by row
numbers. It never reads the held-out test file.

    just simulate 300        # 300 staff minutes per 100 learners
"""

import joblib
import numpy as np
import pandas as pd

from .decision import ALERT, CALL, choose_plan, fill_plan
from .metrics import decision_metrics
from .model_selection import load_development
from .paths import FROZEN_MODELS_FILE, OUTPUTS_DIR
from .scoring import score_cohort
from .settings import load_settings, with_overrides


def reasons_for(row: pd.Series) -> str:
    """Short, human-readable evidence for one learner (transparent rules only)."""
    reasons = []
    if row["days_since_active"] >= 14:
        reasons.append(f"inactive {int(row['days_since_active'])} days")
    if row["assessments_missed"] > 0:
        reasons.append("missed a due assessment")
    if pd.notna(row["score_mean"]) and row["score_mean"] < 40:
        reasons.append(f"early score {row['score_mean']:.0f}")
    if pd.isna(row["score_mean"]):
        reasons.append("no early score yet")
    if row["detector_flag"]:
        reasons.append("unusually low engagement")
    if row["change_flag"]:
        reasons.append("sharp activity drop")
    if row["num_of_prev_attempts"] > 0:
        reasons.append(f"{int(row['num_of_prev_attempts'])} previous attempt(s)")
    return "; ".join(reasons) if reasons else "model risk only"


def simulate(budget_minutes: float) -> str:
    """Plan and fill a worklist for `budget_minutes` on the validation cohort; return the printed summary."""
    settings = with_overrides(load_settings(), "budget", staff_minutes_per_100_learners=budget_minutes)
    bundle = joblib.load(FROZEN_MODELS_FILE)
    _, validation = load_development()
    scored = score_cohort(bundle, validation, settings)

    plan = choose_plan(scored["risk"].to_numpy(), settings["budget"], settings["effects"])
    actions = fill_plan(scored["risk"].to_numpy(), plan)
    scored["action"] = np.select([actions == CALL, actions == ALERT], ["call", "alert"], "none")

    worklist = scored.loc[actions > 0].sort_values("risk", ascending=False).copy()
    worklist.insert(0, "learner", [f"L{i:05d}" for i in worklist.index])
    worklist["risk_interval"] = worklist.apply(lambda r: f"{r['risk_low']:.2f}-{r['risk_high']:.2f}", axis=1)
    worklist["reasons"] = worklist.apply(reasons_for, axis=1)
    columns = ["learner", "code_module", "action", "risk", "risk_interval", "reasons"]
    path = OUTPUTS_DIR / f"simulator_worklist_{int(budget_minutes)}.csv"
    worklist[columns].round(3).to_csv(path, index=False)

    result = decision_metrics(actions, scored["outcome"], settings)
    lines = [
        f"Budget: {budget_minutes:g} staff minutes per 100 learners ({plan['minutes_available']:.0f} minutes for {len(scored)} learners)",
        f"Plan:   {plan['calls']} calls + {plan['alerts']} alerts ({plan['minutes_used']} minutes used)",
        f"Real outcomes on validation 2014B: {result['adverse_coverage']:.1%} of learners who later Fail/Withdraw reached; "
        f"call precision {result['call_precision']:.1%}; {result['helped_per_1000']:.1f} helped per 1,000 under assumed effects",
        "  (choices were made on this cohort, so these are optimistic; the held-out 2014J results are in outputs/test/)",
        "",
        "Top of the worklist (action = call / alert / none; risk = predicted chance of Fail or Withdraw; "
        "reasons = what staff read before calling):",
        worklist[columns].head(10).round(3).to_string(index=False),
        "",
        f"Full worklist: {path}",
    ]
    return "\n".join(lines)
