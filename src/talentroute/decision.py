"""LAYER 4 - Turn warnings into actions under a fixed staff-time budget.

Who decides what
  The learner-support team lead decides, on day 28, which learners get
    * a tutor CALL  (expensive: call_minutes of staff time), or
    * an ALERT      (cheap: alert_minutes; a personalised nudge), or
    * nothing,
  without exceeding staff_minutes_per_100_learners x cohort size / 100.

Two steps, both using only day-28 information
  Step 1 - Staffing plan: how many calls and how many alerts?
     For every possible number of calls, the remaining minutes buy alerts
     (capped at max_alert_share of the cohort). The plan with the highest
     EXPECTED learners helped wins, where
         expected helped = call_effect  x sum(risk of called learners)
                         + alert_effect x sum(risk of alerted learners).
     Risk comes from the classifier's predicted probabilities (not outcomes).
  Step 2 - Fill the plan from a priority order: the highest priorities get
     calls, the next ones get alerts.

Every policy compared in this project fills the SAME plan, so differences come
only from who is chosen, never from spending more time.

Action codes used everywhere: 0 = none, 1 = alert, 2 = call.
"""

import numpy as np

NONE, ALERT, CALL = 0, 1, 2


# =============================================================================
# Step 1 - staffing plan
# =============================================================================
def total_minutes(cohort_size: int, budget: dict) -> float:
    """Staff minutes available for this cohort."""
    return cohort_size * budget["staff_minutes_per_100_learners"] / 100


def choose_plan(risk: np.ndarray, budget: dict, effects: dict) -> dict:
    """Return {"calls": n, "alerts": m} that maximises expected learners helped.

    `risk` must be predicted probabilities (decision-time information only).
    Calls go to the highest-risk learners, alerts to the next ones, so the
    expected value of a plan only needs the sorted risks and cumulative sums.
    """
    n = len(risk)
    minutes = total_minutes(n, budget)
    sorted_risk = np.sort(np.asarray(risk, float))[::-1]
    cumulative = np.concatenate([[0.0], np.cumsum(sorted_risk)])   # cumulative[k] = sum of top k

    alert_cap = int(np.floor(budget["max_alert_share"] * n))
    max_calls = int(min(n, minutes // budget["call_minutes"]))

    best = {"calls": 0, "alerts": 0, "expected_helped": -1.0}
    for calls in range(max_calls + 1):
        minutes_left = minutes - calls * budget["call_minutes"]
        alerts = int(min(alert_cap, n - calls, minutes_left // budget["alert_minutes"]))
        expected = (
            effects["call_effect"] * cumulative[calls]
            + effects["alert_effect"] * (cumulative[calls + alerts] - cumulative[calls])
        )
        if expected > best["expected_helped"] + 1e-12:     # strict: ties keep fewer calls
            best = {"calls": calls, "alerts": alerts, "expected_helped": float(expected)}

    best["minutes_used"] = best["calls"] * budget["call_minutes"] + best["alerts"] * budget["alert_minutes"]
    best["minutes_available"] = float(minutes)
    return best


# =============================================================================
# Step 2 - fill the plan
# =============================================================================
def fill_plan(priority: np.ndarray, plan: dict) -> np.ndarray:
    """Give calls to the top `calls` priorities and alerts to the next `alerts`.

    Ties are broken by row order (stable sort), so results are reproducible.
    """
    order = np.argsort(-np.asarray(priority, float), kind="stable")
    actions = np.full(len(order), NONE, dtype=int)
    actions[order[: plan["calls"]]] = CALL
    actions[order[plan["calls"]: plan["calls"] + plan["alerts"]]] = ALERT
    return actions


def fill_plan_with_reconciliation(
    priority: np.ndarray, detector_flag: np.ndarray, detector_score: np.ndarray, plan: dict, quota: float
) -> np.ndarray:
    """Cross-model reconciliation rule (deeper analysis 1).

    Problem: the classifier and a detector sometimes disagree - the detector
    flags unusual engagement for a learner the classifier does not call.
    Rule: reserve `quota` of the ALERT seats for detector-flagged learners who
    are NOT in the call tier (most unusual first). Note: this pool also
    includes flagged learners who would have received a classifier alert
    anyway, so the rule is broader than "learners the classifier misses".
    Calls are untouched; total seats and minutes are unchanged.
    Scores are never added together, so the different scales of a probability
    and a percentile never get mixed.
    """
    actions = fill_plan(priority, {"calls": plan["calls"], "alerts": 0})
    reserved = int(round(quota * plan["alerts"]))

    # Detector-flagged learners not already called, most unusual first.
    candidates = np.where(detector_flag & (actions == NONE))[0]
    candidates = candidates[np.argsort(-detector_score[candidates], kind="stable")][:reserved]
    actions[candidates] = ALERT

    # Remaining alert seats follow the classifier order.
    remaining = plan["alerts"] - len(candidates)
    order = np.argsort(-np.asarray(priority, float), kind="stable")
    free = order[actions[order] == NONE][:remaining]
    actions[free] = ALERT
    return actions


def _split_seats(total: int, weights: np.ndarray) -> np.ndarray:
    """Split `total` seats in proportion to `weights` (largest-remainder rounding)."""
    exact = total * weights / weights.sum()
    seats = np.floor(exact).astype(int)
    leftovers = np.argsort(-(exact - seats), kind="stable")[: total - seats.sum()]
    seats[leftovers] += 1
    return seats


def fill_plan_by_group(priority: np.ndarray, groups: np.ndarray, plan: dict) -> np.ndarray:
    """Segment-aware alternative: each course gets seats in proportion to its need.

    Need = the sum of predicted risk in that course (decision-time information).
    Inside each course, the highest priorities get calls, then alerts.
    If a course is given more seats than it has learners, the spare seats are
    not wasted: they go to the highest-priority learners still without an action,
    across all courses (this never happened in the reported cohorts, where every
    seat was filled inside its course). Total calls and alerts therefore always
    match the global plan when there are enough learners. This is evaluated as a
    fairness trade-off, not chosen as the deployed rule.
    """
    priority = np.asarray(priority, float)
    labels = np.unique(groups)
    need = np.array([priority[groups == label].sum() for label in labels])
    calls = _split_seats(plan["calls"], need)
    alerts = _split_seats(plan["alerts"], need)
    actions = np.full(len(priority), NONE, dtype=int)
    for label, n_calls, n_alerts in zip(labels, calls, alerts):
        members = np.where(groups == label)[0]
        actions[members] = fill_plan(priority[members], {"calls": int(n_calls), "alerts": int(n_alerts)})

    # Spare seats (only if a course had fewer learners than seats): fill globally by priority.
    order = np.argsort(-priority, kind="stable")
    for action, planned in [(CALL, plan["calls"]), (ALERT, plan["alerts"])]:
        spare = planned - int((actions == action).sum())
        if spare > 0:
            free = order[actions[order] == NONE][:spare]
            actions[free] = action
    return actions


def route_uncertain_calls(actions: np.ndarray, priority: np.ndarray, risk_low: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Uncertainty-aware decisioning (deeper analysis 2, from the proposal).

    A called learner whose risk interval (low end) falls below the risk of the
    last called learner is not a confident call. That learner is sent to a
    manager for a human decision, and the next learner in line takes the call
    seat. Returns (new_actions, manager_queue_mask).
    """
    actions = actions.copy()
    called = np.where(actions == CALL)[0]
    if len(called) == 0:
        return actions, np.zeros(len(actions), dtype=bool)

    seat_threshold = np.min(priority[called])
    uncertain = np.zeros(len(actions), dtype=bool)
    uncertain[called] = risk_low[called] < seat_threshold

    order = np.argsort(-np.asarray(priority, float), kind="stable")
    actions[uncertain] = NONE
    # Promote the next learners (currently alert or none) into the freed call seats.
    promote = [i for i in order if actions[i] != CALL and not uncertain[i]][: int(uncertain.sum())]
    freed_alerts = int(np.sum(actions[promote] == ALERT))
    actions[promote] = CALL
    # Seats freed in the alert tier go to the next learners without any action.
    next_in_line = [i for i in order if actions[i] == NONE and not uncertain[i]][:freed_alerts]
    actions[next_in_line] = ALERT
    return actions, uncertain
