"""LAYER 5b - Every evaluation table, written once and used for both cohorts.

`run_all_analyses(scored, bundle, settings, folder)` is called twice:
  * by `run_validation()` below, for 2014B (development evidence), and
  * by final_test.py, for the held-out 2014J cohort.
Because the same function runs both, the test cohort is judged with exactly
the rules fixed on validation.

Tables (one CSV each)
  ml_metrics.csv            Classifier quality + each other layer's warning quality
  policies.csv              Baseline, ablation and headroom at the SAME staff plan
  policy_differences.csv    Paired student-level bootstrap intervals for key comparisons
  layer_escape.csv          Swiss-cheese view: which adverse learners escape which layers
  sensitivity.csv           Budget frontier + effect ratio + call length + alert cap
  uncertainty.csv           Uncertainty-aware routing of borderline calls
  challenge_sets.csv        Hard groups (no score, inactive, unseen course, returning ...)
  segments.csv              Fairness audit: who gets the seats, by module and demographics
  warned_profiles.csv       Warned learners (call or alert) by real outcome, with scored-learner counts
  reconciliation_by_course.csv  Who gains and who loses a seat by course when detector seats are added
  calibration.csv           Predicted risk vs observed adverse rate (10 bins)
"""

import json

import joblib
import numpy as np
import pandas as pd

from .decision import (ALERT, CALL, NONE, choose_plan, fill_plan, fill_plan_by_group, fill_plan_with_reconciliation,
                       route_uncertain_calls)
from .metrics import decision_metrics, ml_metrics, paired_bootstrap, score_metrics
from .paths import FROZEN_MODELS_FILE, VALIDATION_DIR, ensure_output_folders
from .model_selection import load_development
from .scoring import score_cohort
from .settings import load_settings, with_overrides


# =============================================================================
# Policies - who fills the plan?
# =============================================================================
def build_policies(scored: pd.DataFrame, settings: dict, quota: float) -> tuple[dict, dict]:
    """Return (plan, {policy name: actions}). Every policy fills the SAME plan.

    rule_baseline      proposal baseline: lowest early score / lowest engagement first (no model)
    classifier         frozen classifier risk                       <- the TalentRoute reference
    classifier_reconciled  classifier + reserved alert seats for detector-only flags (frozen quota)
    classifier_course_share  fairness alternative: seats split across courses by predicted need
    detector_only     engagement detector alone (ablation: remove the classifier)
    change_only        behaviour-change detector alone (ablation)
    oracle             knows the real outcomes (headroom: the best any ranking could do)
    """
    plan = choose_plan(scored["risk"].to_numpy(), settings["budget"], settings["effects"])
    risk = scored["risk"].to_numpy()
    policies = {
        "rule_baseline": fill_plan(scored["rule_priority"].to_numpy(), plan),
        "classifier": fill_plan(risk, plan),
        "classifier_reconciled": fill_plan_with_reconciliation(
            risk, scored["detector_flag"].to_numpy(), scored["detector_pct"].to_numpy(), plan, quota
        ),
        "classifier_course_share": fill_plan_by_group(risk, scored["code_module"].to_numpy(), plan),
        "detector_only": fill_plan(scored["detector_pct"].to_numpy(), plan),
        "change_only": fill_plan(scored["change_pct"].to_numpy(), plan),
        # Oracle: real adverse learners first (by risk among them). Not a feasible policy.
        "oracle": fill_plan(scored["adverse"].to_numpy() + 0.001 * risk, plan),
    }
    return plan, policies


def policy_table(scored: pd.DataFrame, policies: dict, settings: dict) -> pd.DataFrame:
    """Decision metrics (helped, coverage, precision, minutes) for every policy on one cohort."""
    rows = [{"policy": name, **decision_metrics(actions, scored["outcome"], settings)} for name, actions in policies.items()]
    return pd.DataFrame(rows)


def policy_differences(scored: pd.DataFrame, policies: dict, settings: dict) -> pd.DataFrame:
    """Paired bootstrap intervals for the comparisons the report relies on."""
    comparisons = [
        ("classifier", "rule_baseline"),            # does the model beat the model-free baseline?
        ("classifier", "detector_only"),            # ablation: classifier vs detector alone
        ("classifier_reconciled", "classifier"),    # does reconciliation add anything?
        ("classifier_course_share", "classifier"),  # what does a fairer course split cost?
        ("oracle", "classifier"),                    # how much headroom is left?
    ]
    repeats = settings["analysis"]["bootstrap_repeats"]
    seed = settings["project"]["seed"]
    rows = []
    for policy_a, policy_b in comparisons:
        interval = paired_bootstrap(
            scored["id_student"].to_numpy(), scored["outcome"], policies[policy_a], policies[policy_b],
            settings, repeats, seed,
        )
        rows.append({"policy_a": policy_a, "policy_b": policy_b, **interval})
    return pd.DataFrame(rows)


# =============================================================================
# ML metrics for every layer
# =============================================================================
def layer_metrics(scored: pd.DataFrame) -> pd.DataFrame:
    """ML metrics of each warning layer's score against real Fail/Withdraw outcomes."""
    adverse = scored["adverse"].to_numpy()
    probabilities = scored.rename(columns={"p_success": "Success", "p_fail": "Fail", "p_withdrawn": "Withdrawn"})
    rows = [{"layer": "classifier", **ml_metrics(scored["outcome"], probabilities[["Success", "Fail", "Withdrawn"]])}]
    for layer, column in [("rule_baseline", "rule_priority"), ("engagement_detector", "detector_pct"), ("change_detector", "change_pct")]:
        rows.append({"layer": layer, "n": len(scored), "adverse_rate": adverse.mean(), **score_metrics(adverse, scored[column].to_numpy())})
    return pd.DataFrame(rows)


def calibration_table(scored: pd.DataFrame) -> pd.DataFrame:
    """Do learners with predicted risk 0.6 really go on to Fail/Withdraw about 60% of the time?"""
    bins = pd.cut(scored["risk"], np.linspace(0, 1, 11), include_lowest=True)
    table = scored.groupby(bins, observed=True).agg(n=("adverse", "size"), mean_predicted=("risk", "mean"), observed=("adverse", "mean"))
    return table.reset_index(names="risk_bin").assign(risk_bin=lambda t: t["risk_bin"].astype(str))


# =============================================================================
# Swiss-cheese escape analysis
# =============================================================================
def layer_escape(scored: pd.DataFrame, classifier_actions: np.ndarray) -> pd.DataFrame:
    """For each layer: how many learners it warns about, and which adverse learners escape.

    Layer A's warning = being in the support plan. Layers B-D have their own
    fixed flag rules. A union of layers would need MORE capacity than the plan,
    so the union rows report how many learners it would flag (its cost).
    The two "outside_plan" columns show what a layer adds as a second net: the
    learners it flags whom the plan leaves without any action, and how many of
    them really Fail or Withdraw (compare with the cohort's adverse rate).
    """
    adverse = scored["adverse"].to_numpy().astype(bool)
    flags = {
        "A_classifier_plan": classifier_actions > 0,
        "B_engagement_detector": scored["detector_flag"].to_numpy(),
        "C_change_detector": scored["change_flag"].to_numpy(),
        "D_assessment_rule": scored["assessment_flag"].to_numpy(),
    }
    any_flag = np.column_stack(list(flags.values())).any(axis=1)
    outside_plan = ~flags["A_classifier_plan"]
    rows = []
    for name, flag in flags.items():
        others = np.column_stack([f for other, f in flags.items() if other != name]).any(axis=1)
        extra = flag & outside_plan                      # empty for layer A itself
        rows.append({
            "layer": name,
            "flagged_n": int(flag.sum()),
            "flagged_share": float(flag.mean()),
            "adverse_caught_share": float(flag[adverse].mean()),
            "precision": float(adverse[flag].mean()) if flag.any() else float("nan"),
            "adverse_caught_only_by_this_layer": int((flag & ~others & adverse).sum()),
            "flagged_outside_plan_n": int(extra.sum()),
            "precision_outside_plan": float(adverse[extra].mean()) if extra.any() else float("nan"),
        })
    rows.append({
        "layer": "union_A_to_D (needs extra capacity)",
        "flagged_n": int(any_flag.sum()),
        "flagged_share": float(any_flag.mean()),
        "adverse_caught_share": float(any_flag[adverse].mean()),
        "precision": float(adverse[any_flag].mean()),
        "adverse_caught_only_by_this_layer": np.nan,
    })
    rows.append({
        "layer": "escaped_every_layer",
        "flagged_n": int((~any_flag & adverse).sum()),
        "flagged_share": float((~any_flag & adverse).sum() / adverse.sum()),   # share of ALL adverse learners
        "adverse_caught_share": np.nan,
        "precision": np.nan,
        "adverse_caught_only_by_this_layer": np.nan,
    })
    return pd.DataFrame(rows)


# =============================================================================
# Sensitivity analysis and decision frontier
# =============================================================================
def sensitivity_table(scored: pd.DataFrame, settings: dict) -> pd.DataFrame:
    """Vary one assumption at a time; the plan is re-chosen each time (as the team would)."""
    grid = settings["analysis"]
    base_call_effect = settings["effects"]["call_effect"]
    scenarios = []
    for budget in grid["budget_grid"]:
        scenarios.append(("budget_minutes_per_100", budget, with_overrides(settings, "budget", staff_minutes_per_100_learners=budget)))
    for ratio in grid["effect_ratio_grid"]:
        scenarios.append(("call_to_alert_effect_ratio", ratio, with_overrides(settings, "effects", alert_effect=base_call_effect / ratio)))
    for minutes in grid["call_minutes_grid"]:
        scenarios.append(("call_minutes", minutes, with_overrides(settings, "budget", call_minutes=minutes)))
    for cap in grid["alert_cap_grid"]:
        scenarios.append(("max_alert_share", cap, with_overrides(settings, "budget", max_alert_share=cap)))

    rows = []
    for assumption, value, scenario in scenarios:
        plan = choose_plan(scored["risk"].to_numpy(), scenario["budget"], scenario["effects"])
        for name, priority in [("rule_baseline", scored["rule_priority"]), ("classifier", scored["risk"]),
                               ("oracle", scored["adverse"] + 0.001 * scored["risk"])]:
            actions = fill_plan(priority.to_numpy(), plan)
            rows.append({"assumption": assumption, "value": value, "policy": name,
                         **decision_metrics(actions, scored["outcome"], scenario)})
    return pd.DataFrame(rows)


# =============================================================================
# Uncertainty-aware decisioning
# =============================================================================
def uncertainty_table(scored: pd.DataFrame, classifier_actions: np.ndarray, settings: dict) -> pd.DataFrame:
    """Compare 'call everyone in the call tier' with 'send unsure calls to a manager'."""
    routed, manager = route_uncertain_calls(classifier_actions, scored["risk"].to_numpy(), scored["risk_low"].to_numpy())
    adverse = scored["adverse"].to_numpy().astype(bool)
    promoted = (routed == CALL) & (classifier_actions != CALL)
    width = (scored["risk_high"] - scored["risk_low"]).to_numpy()
    called = classifier_actions == CALL
    rows = [
        {"policy": "classifier", **decision_metrics(classifier_actions, scored["outcome"], settings)},
        {"policy": "classifier_with_manager_check", **decision_metrics(routed, scored["outcome"], settings)},
    ]
    table = pd.DataFrame(rows)
    table["manager_queue_n"] = [0, int(manager.sum())]
    table["manager_queue_adverse_rate"] = [np.nan, float(adverse[manager].mean()) if manager.any() else np.nan]
    table["promoted_n"] = [0, int(promoted.sum())]
    table["promoted_adverse_rate"] = [np.nan, float(adverse[promoted].mean()) if promoted.any() else np.nan]
    table["median_interval_width_called"] = float(np.median(width[called])) if called.any() else np.nan
    return table


# =============================================================================
# Challenge sets and segments
# =============================================================================
def challenge_masks(scored: pd.DataFrame) -> dict:
    """Groups where average performance can hide weak spots."""
    return {
        "all_learners": np.ones(len(scored), dtype=bool),
        "no_scored_assessment": scored["score_mean"].isna().to_numpy(),
        "almost_inactive (<=3 active days)": (scored["active_days"] <= 3).to_numpy(),
        "unseen_course (module not in training)": (scored["unseen_module"] == 1).to_numpy(),
        "returning_learner": (scored["returning_learner"] == 1).to_numpy(),
        "repeat_attempt (prev_attempts>0)": (scored["num_of_prev_attempts"] > 0).to_numpy(),
        "late_registration (after day 0)": (scored["registration_day"] > 0).to_numpy(),
    }


def _group_row(scored, mask, policies, settings) -> dict:
    """Metrics for one group under the cohort-wide actions (no re-planning per group)."""
    analysis = settings["analysis"]
    part = scored.loc[mask]
    adverse = part["adverse"].to_numpy()
    both_classes = 0 < adverse.sum() < len(adverse)
    row = {
        "n": int(mask.sum()),
        "adverse_n": int(adverse.sum()),
        "adverse_rate": float(adverse.mean()) if len(adverse) else np.nan,
        "interpretable": bool(mask.sum() >= analysis["min_group_n"] and adverse.sum() >= analysis["min_group_adverse"]),
        "classifier_ap": score_metrics(adverse, part["risk"].to_numpy())["adverse_ap"] if both_classes else np.nan,
        "rule_ap": score_metrics(adverse, part["rule_priority"].to_numpy())["adverse_ap"] if both_classes else np.nan,
    }
    for name in ["classifier", "rule_baseline", "classifier_course_share"]:
        metrics = decision_metrics(policies[name][mask], part["outcome"], settings)
        row[f"{name}_coverage"] = metrics["adverse_coverage"]
        row[f"{name}_helped_per_1000"] = metrics["helped_per_1000"]
    row["share_of_cohort"] = float(mask.mean())
    row["share_of_adverse"] = float(adverse.sum() / scored["adverse"].sum())
    row["share_of_classifier_seats"] = float((policies["classifier"][mask] > 0).sum() / max(1, (policies["classifier"] > 0).sum()))
    return row


def challenge_table(scored, policies, settings) -> pd.DataFrame:
    """Share of adverse learners reached in each challenge set (unseen course, returning, ...), per policy."""
    rows = [{"group": name, **_group_row(scored, mask, policies, settings)} for name, mask in challenge_masks(scored).items()]
    return pd.DataFrame(rows)


def segment_table(scored, policies, settings) -> pd.DataFrame:
    """Fairness audit. Demographics are NOT model inputs; they are only used here."""
    rows = []
    for column in ["code_module", "gender", "age_band", "disability", "imd_band"]:
        for group in sorted(scored[column].dropna().astype(str).unique()):
            mask = (scored[column].astype(str) == group).to_numpy()
            rows.append({"segment": column, "group": group, **_group_row(scored, mask, policies, settings)})
    return pd.DataFrame(rows)


def warned_profiles(scored: pd.DataFrame, classifier_actions: np.ndarray) -> pd.DataFrame:
    """Intermediate commitment 2 (challenge set): warned learners by real outcome.

    "Warned" = given a call or an alert by the reference (classifier) plan. For
    each action and outcome (Success / Fail / Withdrawn) the table shows the mean
    profile. `n_with_score` is the denominator behind `score_mean`: only learners
    with an early score count towards that mean. Descriptive only: it shows how
    warned learners who succeeded differ, not why they succeeded.
    """
    columns = ["risk", "score_mean", "assessments_missed", "active_days", "days_since_active",
               "early_clicks_log", "recent_clicks_log", "activity_drop", "num_of_prev_attempts"]
    tables = []
    for action, label in [(CALL, "call"), (ALERT, "alert")]:
        warned = scored.loc[classifier_actions == action]
        profile = warned.groupby("outcome")[columns].mean().round(4)
        profile.insert(0, "n_with_score", warned.groupby("outcome")["score_mean"].count())
        profile.insert(0, "n", warned.groupby("outcome").size())
        profile.insert(0, "action", label)
        tables.append(profile.reset_index()[["action", "outcome", "n", "n_with_score", *columns]])
    return pd.concat(tables, ignore_index=True)


def reconciliation_by_course(scored: pd.DataFrame, policies: dict) -> pd.DataFrame:
    """Intermediate commitment 1: who gains and who loses when detector seats are reserved.

    Both policies fill the SAME plan (same calls, same alerts, same minutes), so a
    learner who gains a seat is matched by one who loses it: the larger union of
    warnings is never credited with a larger budget. Counts only, per course.
    """
    base = policies["classifier"] != NONE
    reconciled = policies["classifier_reconciled"] != NONE
    adverse = scored["adverse"].to_numpy().astype(bool)
    rows = []
    for course in sorted(scored["code_module"].unique()) + ["all courses"]:
        in_course = np.ones(len(scored), bool) if course == "all courses" else (scored["code_module"] == course).to_numpy()
        gained = in_course & reconciled & ~base
        lost = in_course & base & ~reconciled
        rows.append({
            "course": course,
            "learners": int(in_course.sum()),
            "adverse_learners": int((in_course & adverse).sum()),
            "seat_gained": int(gained.sum()),
            "seat_lost": int(lost.sum()),
            "adverse_reached_classifier": int((in_course & base & adverse).sum()),
            "adverse_reached_reconciled": int((in_course & reconciled & adverse).sum()),
            "net_adverse_reached": int((gained & adverse).sum() - (lost & adverse).sum()),
        })
    return pd.DataFrame(rows)


# =============================================================================
# Orchestration
# =============================================================================
def run_all_analyses(scored: pd.DataFrame, bundle: dict, settings: dict, folder) -> dict:
    """Write every table for one cohort into `folder` and return headline numbers."""
    plan, policies = build_policies(scored, settings, bundle["reconciliation_quota"])
    policies_frame = policy_table(scored, policies, settings)

    layer_metrics(scored).to_csv(folder / "ml_metrics.csv", index=False)
    calibration_table(scored).to_csv(folder / "calibration.csv", index=False)
    policies_frame.to_csv(folder / "policies.csv", index=False)
    differences = policy_differences(scored, policies, settings)
    differences.to_csv(folder / "policy_differences.csv", index=False)
    layer_escape(scored, policies["classifier"]).to_csv(folder / "layer_escape.csv", index=False)
    sensitivity_table(scored, settings).to_csv(folder / "sensitivity.csv", index=False)
    uncertainty_table(scored, policies["classifier"], settings).to_csv(folder / "uncertainty.csv", index=False)
    challenge_table(scored, policies, settings).to_csv(folder / "challenge_sets.csv", index=False)
    segment_table(scored, policies, settings).to_csv(folder / "segments.csv", index=False)
    warned_profiles(scored, policies["classifier"]).to_csv(folder / "warned_profiles.csv", index=False)
    reconciliation_by_course(scored, policies).to_csv(folder / "reconciliation_by_course.csv", index=False)

    # Per-learner actions without student IDs (for charts and the simulator).
    worklist = scored.drop(columns=["id_student"]).copy()
    for name, actions in policies.items():
        worklist[f"action_{name}"] = actions
    worklist.to_csv(folder / "scored_cohort.csv", index=False)

    (folder / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    return {"plan": plan, "policies": policies_frame.set_index("policy")[["helped_per_1000", "adverse_coverage"]].round(4).to_dict()}


def run_validation() -> dict:
    """Score the 2014B validation cohort with the frozen bundle and write all tables."""
    ensure_output_folders()
    settings = load_settings()
    bundle = joblib.load(FROZEN_MODELS_FILE)
    _, validation = load_development()
    scored = score_cohort(bundle, validation, settings)
    return run_all_analyses(scored, bundle, settings, VALIDATION_DIR)
