# Leakage controls

"Leakage" = information not available on day 28, or from the held-out cohort, reaching a model, threshold or design choice.

| # | Rule | Where enforced | Checked by |
|---|---|---|---|
| R1 | Eligibility uses only registration facts known on day 28. | `data_prepare.load_enrolments` | data audit counts |
| R2 | VLE clicks count only up to day 28 (pre-course clicks kept). | `data_prepare.engagement_features` | `test_engagement_stops_at_cutoff` |
| R3 | Scores count only if submitted by day 21 (assumed 7-day marking delay); no exams or banked results. | `data_prepare.assessment_features` | `test_scores_need_time_to_arrive` |
| R4 | `final_result` builds the label only. | `MODEL_FEATURES` allowlist | `test_model_features_exclude_outcomes_dates_and_demographics` |
| R5 | `date_unregistration` is used only for eligibility. | same allowlist | same test |
| R6 | Gender, age, disability, IMD, region and education are audit-only. | same allowlist | same test |
| R7 | Split by presentation: train 2013B+2013J, validation 2014B, test 2014J; students seen later are removed from **training** only. | `data_prepare.assign_splits` | `test_prepared_splits_are_separated` |
| R8 | The test cohort has its own file; only `final_test.py` reads it (plus one read-only split test). | `paths.HELDOUT_FILE` | `test_only_final_test_reads_heldout_file` |
| R9 | Every fitted object (imputer, scaler, classifiers, detectors, thresholds, ensemble) is fitted on training rows only. | `model_selection`, `warning_layers` | `test_every_fit_uses_training_rows` |
| R10 | Choices use validation only, by rules fixed in `settings.toml` beforehand (classifier: best AP, simpler within 0.005; detector: best AP; quota: best helped, ties → smaller). | `model_selection.select_and_freeze` | `outputs/validation/selection_*.csv` |
| R11 | The test step refuses to run if models or `settings.toml` differ from the frozen versions (SHA-256). Nothing is changed after test scoring. | `final_test.run_final_test` | `outputs/test/test_run_record.json` |
| R12 | Decision value uses real outcomes, never the model's own scores. | `metrics.decision_metrics` | `test_helped_uses_real_outcomes_not_scores` |
| R13 | The bootstrap resamples **students**, not rows. | `metrics.paired_bootstrap` | code |

## Known gaps and disclosures

* **Validation label timing.** 2013J outcomes did not yet exist on day 28 of 2014B, so validation is a retrospective benchmark, not a faithful replay. The test is unaffected (2014J starts after both 2013 presentations ended). A validation-only check (`just robustness`) re-applies the same rules with 2013B-only training: same classifier and detector.
* **Purge uses later membership.** R7 needs to know who appears in 2014B and 2014J, impossible for a team in 2014. Training is student-disjoint from both later cohorts. Validation and test share 551 students. With the purged rows kept, the same models win (same check).
* **Assumed marking delay; undated withdrawals.** OULAD has no grading timestamp, so the 7-day delay in R3 cannot be verified. 93 Withdrawn learners have no date and are kept as eligible.
* **2014J history.** The Intermediate build evaluated a different model on 2014J. No choice here uses 2014J, but its results had been seen: the test is held out from this build's design, not unseen by anyone.
* **Freeze proves integrity, not chronology.** R11 shows what was scored matches the frozen record, not when. Order of work: rules and settings; selection and validation; two pre-test additions with selection re-run (the course-share policy, never chosen by a metric, and effect-ratio points 12–14); test scored. No setting or model choice changed after that. One later code fix (course-share seats a course cannot use now pass to other courses) never occurs in either cohort: actions identical. The test step was re-run for the post-test table, PR/ROC figure, layer-overlap columns, the per-course seat changes and warned-profile counts promised in the Intermediate, and reproducibility checks.
* **Shipped outputs come from the locked environment** (`uv.lock`, Python 3.14.7); a pandas 3.0.5 run moved one boosting AP (0.751 → 0.749).
* **Validation reuse.** One cohort made three choices, so validation numbers are optimistic: quote the test. The specialist check (`just specialists`) is validation-only too.
