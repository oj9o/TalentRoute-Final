# Data dictionary

One row = one enrolment (student × module × presentation) still enrolled on day 28. Files in `data/processed/`: `development.csv` (train + validation), `heldout_test.csv` (2014J), `purged_training_rows.csv` (robustness check only).

| Column | Type | Role | Meaning / transformation |
|---|---|---|---|
| code_module | text | model input | Course code (one-hot; unseen courses get all zeros) |
| code_presentation, id_student | text / int | key | — |
| registration_day | int | model input | Day registered, relative to start |
| studied_credits, num_of_prev_attempts | int | model input | Known at registration |
| pre_course_clicks_log | float | model input | log(1 + clicks before day 0) |
| early_clicks_log / recent_clicks_log | float | model + detector | log(1 + clicks) on days 0–14 / 15–28 |
| active_days | int | model + detector | Distinct days with any click, days 0–28 |
| days_since_active | int | model + detector | 28 − last active day; 29 = never active |
| activity_types_used | int | model + detector | Distinct VLE activity types touched |
| activity_drop | float | model + change detector | early_clicks_log − recent_clicks_log |
| assessments_due | int | model input | Non-exam assessments due by day 21 |
| assessments_missed | int | model input | Due but not submitted by day 21 |
| score_mean, score_min | float | model input | Non-exam, non-banked scores by day 21; if none, training median + missing flag |
| late_share | float | model input | Share submitted late |
| gender, age_band, disability, imd_band, region, highest_education | text | audit only | — |
| returning_learner | 0/1 | audit only | Has an earlier eligible OULAD enrolment |
| outcome | text | label | Success (Pass/Distinction), Fail, Withdrawn |
| adverse | 0/1 | label | 1 = Fail or Withdrawn |
| split | text | design | train / validation / test |

**Missing values** (`outputs/eda_missing.csv`): score columns 47% (no submission yet), imd_band 4%; no rows dropped.
