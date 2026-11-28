# TalentRoute: project definition

## 1. The decision, in plain words

**Who decides:** the learner-support team lead of a distance-learning programme.
**When:** on day 28 of each course, early enough to act and late enough to have evidence.
**What:** which learners get a **tutor call** (30 staff minutes), which get a **personalised alert** (2 minutes), and which get nothing.
**Constraint:** a fixed staff budget, set at 300 minutes per 100 learners (enough to contact roughly 3 in 10).

Our baseline ranks learners by lowest early scores, using engagement when scores are missing. Poor targeting misses learners and wastes staff time.

**Why OULAD.** Real daily engagement, assessments and outcomes, rarely public for corporate learning (my Sync Dynamics context), which would need retraining; students are not assumed to behave like employees.

## 2. The analytical system

```
OULAD tables -> day-28 features --+-> A  Outcome classifier ---- risk ---> staffing plan (calls vs alerts) + ranking -> worklist
                                  |                                                    ^
                                  +-> B  Engagement detector ---- flags ---------------+ tested reconciliation variant only (no-go)
                                  +-> C  Change detector -------+
                                  +-> D  Assessment rule -------+--> escape analysis and worklist reasons (diagnostic, not ranking)
```

Following the instructor's "Swiss cheese" suggestion, separate warning layers (sharing some inputs) each have holes: who slips through all of them?

* **A. Classifier.** Predicts Success / Fail / Withdrawn (kept separate: they may have different causes); risk = P(Fail) + P(Withdrawn).
* **B. Engagement detector.** Learns normal engagement from training learners; flags the 10% most unusual (Isolation Forest vs one-sided z-score).
* **C. Change detector.** Flags the sharpest 10% activity drops from weeks 1–2 to 3–4.
* **D. Assessment rule.** Flags a missed due assessment or an early score below 40.

**How the parts connect to the decision.**
1. The classifier's probabilities choose the **staffing plan**: how many calls and how many alerts give the most expected benefit within the budget.
2. The classifier ranking fills the plan.
3. A **reconciliation rule** may reserve a share of alert seats for learners whom detector B flags and the classifier does not call. This was tested; it failed its go/no-go, so the worklist is classifier-only.

Scores from different layers are never added: a probability and a percentile are not on one scale (an Intermediate concern).

## 3. The decision rule and its assumptions

| Assumption | Value | Why |
|---|---|---|
| Budget | 300 min / 100 learners | Varied 50–900 |
| Call / alert length | 30 / 2 min | Call with notes vs nudge; varied 15–45 |
| Alert cap | 20% of learners | Avoid alert fatigue; varied 10–30% |
| Call / alert effect | 0.10 / 0.01 | Chance the action turns adverse into success; **not measurable in OULAD**; ratio varied 2–50 |

The plan maximises expected helped (effect × **predicted** risk, summed over contacted learners); results are scored on **real** outcomes (section 5).

## 4. Analyses

Baseline vs proposed (§4), ablation (§5), sensitivity and stability (§6) and the three committed deeper analyses (§7) in [final_report.md](final_report.md).

## 5. Success criteria (fixed before the test run)

* **Primary ML metric:** adverse average precision. It must beat the adverse rate (random ranking) and the rule baseline's AP.
* **Primary decision metric:** learners helped per 1,000 on **real** outcomes: call effect × real adverse learners called + alert effect × real adverse learners alerted. Also: adverse coverage, call precision, wasted minutes.
* **Acting threshold:** the classifier policy must beat the rule baseline on helped per 1,000 on the 2014J test cohort, with a paired student-level 95% interval above zero.
* **Go/no-go for the detector layer:** detector seats are worth keeping only if the reconciliation-minus-classifier interval is above zero.

## 6. Constraints

* **Data:** 2013–2014, seven courses; CCC never in training; about half have no score by day 21. Timing limits: [leakage_controls.md](leakage_controls.md).
* **Compute:** a CPU laptop.
* **Business:** decision support, not automation. No demographic inputs; each worklist row shows plain reasons; deployment needs consent, anonymisation and human review.

## 7. What changed since the proposal, and why

* **Recommender → outlier and change detectors.** With OULAD's few activity types, a recommender learns what successful learners clicked, not what helps.
* **Top 10% → calls versus alerts** with their own minutes, planned within the budget (`decision.choose_plan`).
* **Fail and Withdrawn predicted separately** (three classes); call and alert effects are still shared.
* **Benefit scored on real outcomes,** never on the score used to rank, which removes the circularity.
