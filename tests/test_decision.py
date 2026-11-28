"""Decision-layer tests: budget respected, plans filled correctly, rules keep seat counts."""

import numpy as np

from talentroute.decision import (ALERT, CALL, NONE, choose_plan, fill_plan, fill_plan_by_group,
                                  fill_plan_with_reconciliation, route_uncertain_calls)
from talentroute.metrics import decision_metrics

BUDGET = {"staff_minutes_per_100_learners": 300, "call_minutes": 30, "alert_minutes": 2, "max_alert_share": 0.2}
EFFECTS = {"call_effect": 0.10, "alert_effect": 0.01}


def test_plan_never_exceeds_budget_or_alert_cap():
    risk = np.random.default_rng(0).random(1000)
    plan = choose_plan(risk, BUDGET, EFFECTS)
    assert plan["minutes_used"] <= plan["minutes_available"]
    assert plan["alerts"] <= 0.2 * len(risk)


def test_plan_shifts_to_alerts_when_calls_add_little():
    """A call costs 15 alerts; if it is barely better than one alert, the plan buys more alerts."""
    risk = np.random.default_rng(2).random(200)
    budget = {**BUDGET, "max_alert_share": 1.0}
    weak_call = choose_plan(risk, budget, {"call_effect": 0.011, "alert_effect": 0.01})
    strong_call = choose_plan(risk, budget, {"call_effect": 0.50, "alert_effect": 0.01})
    assert weak_call["alerts"] > strong_call["alerts"]
    assert weak_call["calls"] < strong_call["calls"]


def test_fill_plan_gives_calls_to_highest_priority():
    actions = fill_plan(np.array([0.1, 0.9, 0.5, 0.7]), {"calls": 1, "alerts": 2})
    assert list(actions) == [NONE, CALL, ALERT, ALERT]


def test_reconciliation_keeps_seat_counts():
    rng = np.random.default_rng(1)
    risk, detector = rng.random(500), rng.random(500)
    plan = {"calls": 40, "alerts": 100}
    actions = fill_plan_with_reconciliation(risk, detector > 0.9, detector, plan, quota=0.2)
    assert (actions == CALL).sum() == 40
    assert (actions == ALERT).sum() == 100


def test_uncertainty_routing_keeps_call_count():
    risk = np.linspace(1, 0, 50)
    actions = fill_plan(risk, {"calls": 10, "alerts": 10})
    risk_low = risk - 0.2                                # wide intervals: some calls are unsure
    routed, manager = route_uncertain_calls(actions, risk, risk_low)
    assert (routed == CALL).sum() == 10
    assert (routed == ALERT).sum() == 10
    assert manager.sum() > 0
    assert not np.any((routed > 0) & manager)            # manager cases are not also contacted


def test_helped_uses_real_outcomes_not_scores():
    settings = {"effects": EFFECTS, "budget": BUDGET}
    actions = np.array([CALL, CALL, ALERT, NONE])
    outcome = np.array(["Fail", "Success", "Withdrawn", "Fail"])
    result = decision_metrics(actions, outcome, settings)
    # 1 adverse learner called (0.10) + 1 adverse learner alerted (0.01) over 4 learners.
    assert abs(result["helped_per_1000"] - 1000 * 0.11 / 4) < 1e-9
    assert abs(result["adverse_coverage"] - 2 / 3) < 1e-9


def test_course_share_keeps_totals_and_gives_every_course_seats():
    from talentroute.decision import fill_plan_by_group
    rng = np.random.default_rng(3)
    risk = rng.random(300)
    groups = np.array(["AAA"] * 250 + ["BBB"] * 50)
    risk[250:] *= 0.3                                   # BBB looks low-risk overall
    actions = fill_plan_by_group(risk, groups, {"calls": 30, "alerts": 60})
    assert (actions == CALL).sum() == 30 and (actions == ALERT).sum() == 60
    assert (actions[250:] > 0).sum() > 0


def test_course_share_reuses_seats_a_small_course_cannot_fill():
    """A tiny but very risky course is allotted more seats than it has learners:
    the spare seats must go to other learners, so the plan is still fully used."""
    priority = np.array([1.0, 1.0] + [0.05] * 8)            # course A: 2 learners, course B: 8
    groups = np.array(["A", "A"] + ["B"] * 8)
    actions = fill_plan_by_group(priority, groups, {"calls": 3, "alerts": 3})
    assert (actions == CALL).sum() == 3 and (actions == ALERT).sum() == 3


def test_reconciliation_by_course_balances_gains_and_losses():
    """Intermediate commitment 1: with the same plan, every seat gained is a seat lost elsewhere."""
    import pandas as pd
    from talentroute.analyses import reconciliation_by_course

    rng = np.random.default_rng(2)
    risk, detector = rng.random(600), rng.random(600)
    scored = pd.DataFrame({"code_module": rng.choice(["AAA", "BBB", "CCC"], 600),
                           "adverse": (rng.random(600) < 0.4).astype(int)})
    plan = {"calls": 40, "alerts": 100}
    policies = {"classifier": fill_plan(risk, plan),
                "classifier_reconciled": fill_plan_with_reconciliation(risk, detector > 0.9, detector, plan, quota=0.2)}
    table = reconciliation_by_course(scored, policies).set_index("course")
    total = table.loc["all courses"]
    assert total["seat_gained"] == total["seat_lost"] > 0
    assert table.drop("all courses")["net_adverse_reached"].sum() == total["net_adverse_reached"]
    assert total["adverse_reached_reconciled"] - total["adverse_reached_classifier"] == total["net_adverse_reached"]
