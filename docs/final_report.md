# TalentRoute: final report

*Mouza Aldarmaki · MAAI7101. Each number comes from the file named beside it (`outputs/`, written by the `just` recipe in brackets). "Learners" = enrolments; "adverse" = the learner later failed or withdrew; AP (average precision) = how well a ranked list puts adverse learners at the top.*

## 1. Executive summary

* **The problem.** On day 28 of a course, a learner-support team lead has 300 staff minutes per 100 learners: a 30-minute call, a 2-minute alert, or nothing for each learner. Who comes first?
* **What was built.** A classifier that predicts Success, Fail or Withdrawn; outlier and change detectors as extra warning layers; and a planner that turns risks into a call/alert plan within the budget, ending in a worklist with plain reasons (`just app`).
* **Headline result (held-out 2014J cohort, 9,210 learners).** At the same 27,630 staff minutes the classifier reaches **45.8%** of learners who later fail or withdraw, against **40.8%** for the rule baseline: **+1.28 learners helped per 1,000** (95% interval 1.01–1.56). The pre-declared acting threshold is met.
* **What did not work.** Reserving alert seats for detector flags added nothing (**no-go**), so the worklist is classifier-only. The engagement detector alone scored higher on test (7.34 vs 6.30 helped), but the classifier reached more adverse learners and won on validation, where the choice was made.
* **Top recommendation.** Pilot the classifier worklist on the next cohort with a day-28 course-shift check, and randomise calls versus alerts so real effects replace the assumed ones (§8).

## 2. Problem recap and changes since the Intermediate report

Intermediate snapshot: [oj9o/talentroute-learner-support](https://github.com/oj9o/talentroute-learner-support). **Carried forward:** the day-28 decision, OULAD (Kuzilek et al., 2015; CC BY 4.0), learners still enrolled on day 28, scores counted only if submitted by day 21, the temporal split (train 2013B+2013J, validation 2014B, test 2014J), three outcome classes, classification plus engagement outlier detection, the rule baseline and the three committed deeper analyses (§7). **Reimplemented:** the code, the planner and the selection on 2014B.

**What changed, and why.**
* **Code reorganised into five layers** (data, warning layers, decision, evaluation, analyses) to answer the "dense code" feedback.
* **Selection re-run on 2014B and frozen before test scoring**, because the Intermediate candidate had already been evaluated on 2014J ([leakage_controls.md](leakage_controls.md)).
* **A planner replaces the fixed review/alert reservation**, so calls and alerts are weighed by cost and effect; a z-score detector, a change detector and an assessment rule were added as Swiss-cheese layers.
* **Primary decision metric:** learners helped per 1,000 on real outcomes (this rebuild's criterion); the Intermediate's fixed-effort coverage is reported beside it.

| Feedback | What changed |
|---|---|
| Proposal (four points) | [project_definition.md](project_definition.md) §7 |
| Intermediate: reviews and alerts counted equally | Weighted by assumed effects; wasted minutes reported |
| Intermediate: probability blended with percentile | Scores never added; detectors enter only through a seat quota |
| Intermediate: dense code, self-verifying files | Small modules in five layers; one fingerprint file, which only checks that results reproduce |
| Intermediate: problem unclear | Definition opens with who, when, what, constraint |
| Intermediate: no budget curve or queue view | Budget curve, queue-by-course, frontier |
| Intermediate: concentrated failures (GGG, gender) | Fairness audit; course-share alternative (§7.3) |
| Intermediate: purging selects the population | Validation/test keep everyone; returning-learner challenge set; no-purge stability check (§6) |
| Intermediate: rule is an assumed workflow | Labelled as the project's assumed baseline |
| Intermediate: three final commitments | Executed on 2014B (§7) |

## 3. Proposed system

```
OULAD tables -> day-28 features --+-> A  Outcome classifier ---- risk ---> planner (calls vs alerts) + ranking -> worklist (just app)
                                  |                                                  ^
                                  +-> B  Engagement detector ---- flags -------------+ reconciliation quota (tested, no-go)
                                  +-> C  Change detector -------+
                                  +-> D  Assessment rule -------+--> escape analysis and worklist reasons
```

* **A. Classifier** (`warning_layers.py`). Three-class logistic regression; risk = P(Fail) + P(Withdrawn). Chosen because its probabilities drive the plan and a manager can read it.
* **B. Engagement detector.** Fitted on training engagement; flags learners beyond the training cohort's 10% cut-off.
* **C. Change detector** (activity drop from weeks 1–2 to 3–4) and **D. assessment rule** (a missed assessment or an early score below 40) explain who slips through and write the worklist reasons.
* **Decision layer** (`decision.py`). The planner chooses the number of calls and alerts that maximises expected helped (effect × predicted risk) within the budget and the 20% alert cap; the classifier ranking fills the plan; an optional quota reserves alert seats for detector-only flags. Every assumption is a parameter in `configs/settings.toml`.
* **Improvement over the baseline.** The rule baseline (lowest early score, engagement when no score) fills the same plan; the proposed system ranks by predicted risk (§4.3).

**Staffing plan** (`test/plan.json`, `just evaluate`): 799 calls + 1,830 alerts = 27,630 minutes on 2014J.

## 4. Evaluation setup and results

### 4.1 Metrics

* **Primary ML metric: adverse AP.** The team acts on a ranked list with room for about 3 in 10, so what matters is how well the top of the list is filled. Fail and Withdrawn AP, ROC-AUC and calibration are also reported.
* **Primary decision metric: learners helped per 1,000** = 1,000 × (call effect 0.10 × real adverse learners called + alert effect 0.01 × real adverse learners alerted) / cohort size. The effects are scenario values, never model scores. Also: adverse coverage, call precision, wasted minutes.

### 4.2 Evaluation method

Temporal holdout: a team in 2014 can only learn from earlier presentations, so the model is fitted on 2013. We selected the classifier, detector and quota on 2014B, froze them, and reproduced the reported 2014J predictions in later runs. Features stop at day 28; scores count only if submitted by day 21 (assumed marking delay). Training shares no student with later cohorts; validation and test share 551 students (`outputs/data_audit.json`). Every fitted object uses training rows only ([leakage_controls.md](leakage_controls.md): 13 rules, each with its check). EDA on development data only (`outputs/eda_facts.json`): 47.5% have no score by day 21 (GGG 99.5%), so engagement carries the early signal; learners active on at most 3 days (18.7%) are 68.4% adverse.

### 4.3 Results: baseline vs proposed (`just evaluate`)

**ML level** (`ml_metrics.csv`):

| Layer | Validation AP | Test AP | Test ROC-AUC |
|---|---|---|---|
| Random ranking (adverse rate) | 0.484 | 0.408 | 0.500 |
| Rule baseline | 0.690 | 0.530 | 0.667 |
| **Classifier (proposed)** | **0.762** | **0.581** | **0.711** |
| Engagement detector | 0.645 | 0.587 | 0.677 |
| Activity-drop detector | 0.493 | 0.423 | 0.472 |

Spread of the primary ML metric: classifier validation AP across alternative training sets is 0.724 (2013B only), 0.758 (unpurged) and 0.762 (frozen setup) (`checks/selection_robustness.csv`). On test, Fail AP is 0.315 and Withdrawn AP 0.343. Calibration breaks in the top band: learners predicted at 0.93 failed or withdrew only 57% of the time (`test/calibration.csv`).

**Decision level** (`test/policies.csv`): see the ablation table (§5). Paired student-level 95% intervals on test (`test/policy_differences.csv`): classifier − rule **+1.28 helped** (1.01–1.56) and +5.0 coverage points (the Intermediate's fixed-effort criterion; 3.5–6.5).

### 4.4 Hyperparameter tuning

Tuned on 2014B validation only, by pre-declared rules in `configs/settings.toml` (seed 7101), then frozen (`selection_*.csv`, `just run-model`):

| What | Candidates | Rule | Settled |
|---|---|---|---|
| Classifier | logistic (C = 1.0); gradient boosting, 150 iterations, learning rate 0.07, 7 or 15 leaves | Highest AP; simpler within 0.005 | Logistic, AP 0.762 (0.749, 0.740) |
| Detector | Isolation Forest (200 trees, 512 samples); one-sided z-score | Highest AP | z-score, AP 0.645 (0.571) |
| Reconciliation quota (decision layer) | 0%, 5%, 10%, 20% of alert seats | Highest helped; ties → smaller | 5%, by one adverse learner over 0% |

Budget, durations, alert cap and effects are assumptions, not tuned: they are swept in §6.

### 4.5 Interpretation

The gain over the rule clears the pre-declared threshold (paired interval above zero) on both helped and coverage. It is modest: 1.28 per 1,000 is about 13 learners per 10,000 under the assumed effects, with no extra staff. The system still falls short where scores are missing (§7.2), in miscalibrated top risks, and for the 44% of adverse learners no layer flags (§7.1).

## 5. Ablation (`just ablation`)

Each component is removed or swapped while every policy fills the same plan (799 calls + 1,830 alerts), so the table compares rankings at one action mix:

| Policy | Helped / 1,000 | Adverse reached | Call precision |
|---|---|---|---|
| Rule baseline (no model) | 5.02 | 40.8% | 42.9% |
| **Classifier (proposed)** | **6.30** | **45.8%** | **56.7%** |
| Classifier + detector seats | 6.30 | 45.8% | 56.7% |
| Engagement detector only | 7.34 | 41.1% | 72.6% |
| Activity-drop detector only | 5.16 | 28.2% | 51.3% |
| Oracle (knows outcomes) | 10.66 | 70.0% | 100% |

* **Classifier vs rule:** the model earns its place (§4.3).
* **Detector seats:** reconciliation − classifier is 0.0 coverage points (helped interval −0.01 to +0.02): **no-go**, as pre-declared.
* **Detector instead of classifier:** classifier − detector −1.05 helped (−1.48 to −0.57) but +4.7 coverage points on test; on validation the classifier won on helped (+1.52). The detector's calls are more precise; the classifier reaches more learners.
* **Headroom:** the oracle shows the ranking ceiling for this mix.

## 6. Sensitivity and stability (`just sensitivity`)

**Sweep** (`sensitivity.csv`, `figures/*_frontier.png`). Changing one assumption at a time (budget 50–900, call 15–45 minutes, alert cap 10–30%, effect ratio 2–50), the classifier beats the rule on helped in all 24 scenarios on each cohort. Joint changes are not tested. On test, 300 → 450 minutes lifts the classifier from 6.30 to 9.57 helped.

**Break-even** (validation, `figures/validation_effect_ratio.png`). Calls always use most minutes (16,920 of 19,522 at ratios 2–10). The planner starts trading alerts for calls once a call is worth about 12 alerts (1,077 alerts, down from 1,301) and keeps only 12 alerts from 15 (650 calls).

**Stability** (validation only, `checks/selection_robustness.csv`). Re-running the same rules on alternative training splits, 2013B only (the outcomes a team had on day 28 of 2014B) or keeping the purged rows, picks the same classifier and detector. Seeds are fixed everywhere and a small pipeline run gives identical output twice (`tests/test_reproducibility.py`).

## 7. Deeper analyses (`just deep-dives`)

The three ideas committed in the Intermediate report, executed on 2014B; 2014J breakdowns are retrospective descriptions of frozen actions.

### 7.1 Cross-model reconciliation

**Finding.** Under one total quota, detector seats barely change the total but move support between courses: on validation their 35 swapped seats reach 19 more adverse learners in GGG and 18 fewer elsewhere, one more overall (`validation/reconciliation_by_course.csv`); on test the net gain is zero (`test/reconciliation_by_course.csv`). On test, 1,657 of 3,755 adverse learners (44%) trigger no layer (`test/layer_escape.csv`), and of the 212 detector flags the plan leaves out, 50.9% fail or withdraw (cohort 40.8%).
**Sharpens the recommendation:** keep the worklist classifier-only at today's budget; trial detector alerts when capacity grows. The 50.9% adverse rate supports testing whom to contact, not that the alert helps.

### 7.2 Challenge-set evaluation

**Finding.** The classifier beats the rule on the unseen course CCC (48.0% vs 29.9% reached), returning learners and repeat attempts; the rule wins on learners with no score yet (65.2% vs 55.7%), almost-inactive learners and late registrations (`test/challenge_sets.csv`). Warned profiles keep the scored denominator: on validation, 19 of 45 called learners who succeeded had a score (`validation/warned_profiles.csv`).
**Sharpens the recommendation:** staff should read the worklist reason; a learner with no score and little activity is where the model is weakest.

### 7.3 Segment-specific analysis

**Finding.** One logistic model per course where training rows pass the group guards (CCC falls back to the global model) gives AP 0.758 against 0.762 for the global one: better for DDD, EEE and FFF, worse for BBB and GGG (`checks/module_specialists.csv`). By course, the classifier reaches 12.1% of GGG's adverse learners (rule: 90.1%), EEE 22.6%, AAA 10.5% (`test/segments.csv`). Sharing seats by course need lifts GGG to 34.8% and helped by +1.72 on test (1.29–2.12) but −0.16 on validation, and widens the gender gap from 2.2 to 9.1 points.
**Sharpens the recommendation:** keep one global model; treat course-share seats as a leadership trial, not a default.

**Also run.** Uncertainty-aware decisioning (`uncertainty.csv`): sending uncertain calls to a manager lowered helped from 6.30 to 6.15, so it is not recommended.

## 8. Insights and recommendations

| Insight | Action | Holds when |
|---|---|---|
| The classifier ranking beats the score/engagement rule | Use the classifier worklist (`just app 300`); staff read each reason before calling | All 24 swept scenarios |
| Alerts still pay at the assumed effects | Keep the planner's mix: calls first, alerts fill the remaining minutes | A call is worth under about 12 alerts; above that the plan shifts minutes to calls (§6) |
| More minutes buy a lot | Ask for 450 minutes per 100 learners if possible | Effects at least as assumed |
| Detector seats add nothing at this budget | No reconciliation quota now; trial detector alerts when capacity grows | Today's 300-minute budget |
| Score-less courses are under-served | Trial course-share seats with a gender check | Leadership accepts the trade-off |

## 9. Limitations and risks

* **Assumed effects.** Call and alert effects are scenario values, the same for Fail and Withdrawn; "helped" is not a measured outcome.
* **Course shift (post-test diagnosis,** `test/post_test_course_shift_diagnosis.csv`**).** In 2014J, 41.3% of BBB's mean early scores were below 10 and 57.6% equal to 100 (none below 10 in training); of BBB's 734 learners predicted above 0.8, only 40.2% failed or withdrew, against 81.9–91.1% in CCC, DDD and FFF. Reported, not acted on. **Check each course's early scores against training on day 28 before calling.**
* **Fairness.** Score-less courses get few seats; gender coverage is close on test (women 44.5%, men 46.7%), not on validation (38.2% vs 51.3%).
* **Timing and history.** Validation is retrospective (2013J outcomes were not known on 2014B's day 28); the Intermediate build had evaluated 2014J; validation and test share students ([leakage_controls.md](leakage_controls.md)).
* **Training population.** The purge removed rows with a 47.6% adverse rate (kept: 43.9%); the stability check shows it did not change the choices.
* **Uncritical use.** The list ranks; it does not decide. Without consent, review and the course-shift check, a miscalibrated course (BBB) would absorb calls.

## 10. Connection to the original problem and next steps

The proposal asked how a team with limited staff time should choose whom to support. The analysis answers that for distance-learning support: a transparent classifier plus a cost-aware planner beats the current rule at equal effort, and the extra warning layers explain who is missed. What changed: the recommender became detectors, Fail and Withdrawn stay separate, and benefit is scored on real outcomes. Unresolved: the true effect of a call or an alert, and transfer to corporate learning (Sync Dynamics clients). The most valuable next step is a randomised pilot of calls versus alerts on the next cohort, with the day-28 course-shift check.

## Appendix: how the course is applied

| Course topic | Where it appears |
|---|---|
| Environment and LLMs | `uv.lock` pins Python 3.14 and packages; `just` runs each step; seeds, checksums, tests; LLM checks below |
| Visualisation and EDA | Eight EDA plots incl. budget curve; frontier, queue, Swiss-cheese, PR/ROC with one colour meaning |
| Regression vs classification | The target is a category (withdrawn learners have no mark to regress on), so classification; logistic regression applies regression to class probabilities |
| Classification and evaluation | Three-class logistic vs boosting; temporal split, AP/ROC/PR, calibration, bootstrap |
| Decisions under constraints | Budgeted call/alert plan, sensitivity, frontier, break-even, uncertainty |
| Outlier detection | Isolation Forest vs z-score, activity drop, go/no-go |

**How LLM help was checked.** LLM assistants helped write code and review drafts; nothing was taken on trust: 21 tests run in `just pipeline`, every number was recomputed from its file, a second LLM re-ran the project in the locked environment, and `just verify-frozen` fails on any changed byte.
