"""LAYER 2 - Build one row per enrolment with only what is known on day 28.

An "enrolment" is one student on one module in one presentation
(key = code_module, code_presentation, id_student).

Leakage rules applied here (each is also listed in docs/leakage_controls.md):
  R1  Eligibility uses only registration facts known on day 28.
  R2  VLE clicks are counted only up to day 28 (pre-course days included,
      because they happened before the decision).
  R3  An assessment score is used only if it was submitted on or before
      day 28 - score_delay_days (the score must be back in time). Exams and
      "banked" results carried from an earlier attempt are excluded.
  R4  The outcome (final_result) is used only to build the label, never a feature.
  R5  date_unregistration is used only for eligibility, never as a feature.
  R6  Demographics are kept for the fairness audit only, never as features.
  R7  Split by presentation in time order: train 2013B+2013J, validation
      2014B, test 2014J. A student who appears in validation or test has
      his/her earlier rows removed from TRAINING, so the model never learns
      from a person it is later scored on. Validation and test keep everyone,
      so they still describe the real day-28 population.
  R8  The test rows are written to a separate file that only final_test.py reads.
"""

import json

import numpy as np
import pandas as pd

from .paths import DEVELOPMENT_FILE, HELDOUT_FILE, OUTPUTS_DIR, PURGED_TRAIN_FILE, RAW_DIR, ensure_output_folders
from .settings import load_settings

ENROLMENT_KEY = ["code_module", "code_presentation", "id_student"]

# Columns that are allowed to enter a model. Anything not listed here cannot
# reach a model, which is the main protection against accidental leakage.
NUMERIC_FEATURES = [
    "registration_day",          # days before (-) / after (+) course start the student registered
    "studied_credits",
    "num_of_prev_attempts",
    "pre_course_clicks_log",     # log(1 + clicks before day 0)
    "early_clicks_log",          # log(1 + clicks on days 0-14)
    "recent_clicks_log",         # log(1 + clicks on days 15-28)
    "active_days",               # distinct days with any click, days 0-28
    "days_since_active",         # 28 - last active day (29 = never active)
    "activity_types_used",       # distinct VLE activity types touched
    "activity_drop",             # early_clicks_log - recent_clicks_log (positive = slowing down)
    "assessments_due",           # non-exam assessments due by the score cut-off day
    "assessments_missed",        # of those, how many were not submitted
    "score_mean",                # mean score of qualifying submissions (missing if none)
    "score_min",
    "late_share",                # share of qualifying submissions handed in after the due date
]
CATEGORICAL_FEATURES = ["code_module"]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Engagement-only columns used by the outlier and change detectors.
ENGAGEMENT_FEATURES = [
    "pre_course_clicks_log",
    "early_clicks_log",
    "recent_clicks_log",
    "active_days",
    "days_since_active",
    "activity_types_used",
]

# Kept for the fairness audit only (rule R6).
AUDIT_COLUMNS = ["gender", "age_band", "disability", "imd_band", "region", "highest_education"]


# -----------------------------------------------------------------------------
# Step 1: who is still enrolled on day 28?
# -----------------------------------------------------------------------------
def load_enrolments(cutoff_day: int) -> tuple[pd.DataFrame, dict]:
    """Join student info with registration dates and keep day-28-eligible rows."""
    info = pd.read_csv(RAW_DIR / "studentInfo.csv", na_values=["?"])
    registration = pd.read_csv(RAW_DIR / "studentRegistration.csv", na_values=["?"])
    if info.duplicated(ENROLMENT_KEY).any() or registration.duplicated(ENROLMENT_KEY).any():
        raise ValueError("Duplicate enrolment keys in the raw data")

    enrolments = info.merge(registration, on=ENROLMENT_KEY, validate="one_to_one")

    registered_by_cutoff = enrolments["date_registration"] <= cutoff_day
    still_enrolled = enrolments["date_unregistration"].isna() | (
        enrolments["date_unregistration"] > cutoff_day
    )
    eligible = registered_by_cutoff & still_enrolled

    audit = {
        "raw_enrolments": int(len(enrolments)),
        "missing_registration_date": int(enrolments["date_registration"].isna().sum()),
        "left_before_cutoff": int((registered_by_cutoff & ~still_enrolled).sum()),
        "eligible_enrolments": int(eligible.sum()),
        # Withdrawn without a date: we cannot tell if they had left by day 28,
        # so they stay eligible (the conservative choice) and are counted here.
        "withdrawn_without_date_kept": int(
            (eligible & (enrolments["final_result"] == "Withdrawn")
             & enrolments["date_unregistration"].isna()).sum()
        ),
    }
    return enrolments.loc[eligible].copy(), audit


# -----------------------------------------------------------------------------
# Step 2: engagement features from the click log (rule R2)
# -----------------------------------------------------------------------------
def engagement_features(cutoff_day: int, early_window_end: int) -> pd.DataFrame:
    """Summarise each enrolment's VLE clicks up to the cutoff day.

    studentVle.csv is about 450 MB, so it is read in chunks and every chunk is
    reduced to per-enrolment sums before the chunks are combined.
    """
    site_types = pd.read_csv(RAW_DIR / "vle.csv")[["id_site", "activity_type"]]
    daily_parts = []
    for chunk in pd.read_csv(RAW_DIR / "studentVle.csv", chunksize=1_000_000):
        chunk = chunk.loc[chunk["date"] <= cutoff_day]          # nothing after the decision
        chunk = chunk.merge(site_types, on="id_site", how="left")
        daily_parts.append(
            chunk.groupby(ENROLMENT_KEY + ["date", "activity_type"], as_index=False)["sum_click"].sum()
        )
    clicks = pd.concat(daily_parts, ignore_index=True)

    # Re-aggregate because the same day can be split across two chunks.
    clicks = clicks.groupby(ENROLMENT_KEY + ["date", "activity_type"], as_index=False)["sum_click"].sum()

    is_pre = clicks["date"] < 0
    is_early = clicks["date"].between(0, early_window_end)
    is_recent = clicks["date"].between(early_window_end + 1, cutoff_day)
    in_course = clicks["date"] >= 0

    clicks["pre_clicks"] = np.where(is_pre, clicks["sum_click"], 0)
    clicks["early_clicks"] = np.where(is_early, clicks["sum_click"], 0)
    clicks["recent_clicks"] = np.where(is_recent, clicks["sum_click"], 0)
    clicks["course_day"] = np.where(in_course, clicks["date"], np.nan)

    summary = clicks.groupby(ENROLMENT_KEY).agg(
        pre_clicks=("pre_clicks", "sum"),
        early_clicks=("early_clicks", "sum"),
        recent_clicks=("recent_clicks", "sum"),
        active_days=("course_day", "nunique"),
        last_active_day=("course_day", "max"),
        activity_types_used=("activity_type", "nunique"),
    )
    return summary.reset_index()


# -----------------------------------------------------------------------------
# Step 3: assessment features (rule R3)
# -----------------------------------------------------------------------------
def assessment_features(cutoff_day: int, score_delay_days: int) -> pd.DataFrame:
    """Count due / missed / scored non-exam assessments known by the score cut-off."""
    score_cutoff = cutoff_day - score_delay_days
    assessments = pd.read_csv(RAW_DIR / "assessments.csv", na_values=["?"])
    submissions = pd.read_csv(RAW_DIR / "studentAssessment.csv", na_values=["?"])

    coursework = assessments.loc[assessments["assessment_type"] != "Exam"]

    # How many assessments were due by the score cut-off (the schedule is public in advance).
    due = (
        coursework.loc[coursework["date"] <= score_cutoff]
        .groupby(["code_module", "code_presentation"])
        .size()
        .rename("assessments_due")
        .reset_index()
    )

    # Submissions that count: coursework, not banked, handed in by the score cut-off.
    known = submissions.merge(coursework, on="id_assessment", validate="many_to_one")
    known = known.loc[(known["is_banked"] == 0) & (known["date_submitted"] <= score_cutoff)].copy()
    known["late"] = (known["date_submitted"] > known["date"]).astype(int)
    known["was_due"] = (known["date"] <= score_cutoff).astype(int)

    per_enrolment = known.groupby(ENROLMENT_KEY).agg(
        submitted_due=("was_due", "sum"),
        score_mean=("score", "mean"),
        score_min=("score", "min"),
        late_share=("late", "mean"),
    )
    return per_enrolment.reset_index(), due


# -----------------------------------------------------------------------------
# Step 4: put everything together
# -----------------------------------------------------------------------------
def build_feature_table(settings: dict) -> tuple[pd.DataFrame, dict]:
    """Return the full eligible table (all presentations) with features and labels."""
    data_settings = settings["data"]
    cutoff = data_settings["cutoff_day"]

    table, audit = load_enrolments(cutoff)

    engagement = engagement_features(cutoff, data_settings["early_window_end"])
    table = table.merge(engagement, on=ENROLMENT_KEY, how="left", validate="one_to_one")
    for column in ["pre_clicks", "early_clicks", "recent_clicks", "active_days", "activity_types_used"]:
        table[column] = table[column].fillna(0)          # no rows in the log = no clicks

    scores, due = assessment_features(cutoff, data_settings["score_delay_days"])
    table = table.merge(scores, on=ENROLMENT_KEY, how="left", validate="one_to_one")
    table = table.merge(due, on=["code_module", "code_presentation"], how="left", validate="many_to_one")
    table["assessments_due"] = table["assessments_due"].fillna(0)
    table["submitted_due"] = table["submitted_due"].fillna(0)
    # score_mean / score_min / late_share stay missing when nothing was submitted;
    # the model's imputer (fitted on training rows only) handles them.

    # Derived features.
    table["registration_day"] = table["date_registration"]
    table["pre_course_clicks_log"] = np.log1p(table["pre_clicks"])
    table["early_clicks_log"] = np.log1p(table["early_clicks"])
    table["recent_clicks_log"] = np.log1p(table["recent_clicks"])
    table["days_since_active"] = cutoff - table["last_active_day"].fillna(-1)
    table["activity_drop"] = table["early_clicks_log"] - table["recent_clicks_log"]
    table["assessments_missed"] = (table["assessments_due"] - table["submitted_due"]).clip(lower=0)

    # Label (rule R4). adverse = 1 for Fail or Withdrawn.
    table["outcome"] = table["final_result"].replace({"Pass": "Success", "Distinction": "Success"})
    table["adverse"] = (table["outcome"] != "Success").astype(int)

    return table, audit


def assign_splits(table: pd.DataFrame, data_settings: dict) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Label each row train / validation / test and apply rule R7.

    Returns the kept rows, the audit counts and the removed TRAINING rows
    (2013 presentations only), which the robustness check uses.
    """
    split_of = {name: "train" for name in data_settings["train_presentations"]}
    split_of[data_settings["validation_presentation"]] = "validation"
    split_of[data_settings["test_presentation"]] = "test"
    table["split"] = table["code_presentation"].map(split_of)
    if table["split"].isna().any():
        raise ValueError("A presentation is not assigned to any split")

    later_students = set(table.loc[table["split"] != "train", "id_student"])
    overlap = (table["split"] == "train") & table["id_student"].isin(later_students)

    # A learner is a "returning learner" if they appear in an earlier presentation
    # of OULAD. Used only to report results for this group separately.
    first_seen = table.groupby("id_student")["code_presentation"].transform("min")
    table["returning_learner"] = (table["code_presentation"] > first_seen).astype(int)

    audit = {
        "train_rows_removed_for_identity_overlap": int(overlap.sum()),
        "removed_rows_adverse_rate": round(float(table.loc[overlap, "adverse"].mean()), 4),
        "kept_train_rows_adverse_rate": round(
            float(table.loc[(table["split"] == "train") & ~overlap, "adverse"].mean()), 4
        ),
    }
    return table.loc[~overlap].copy(), audit, table.loc[overlap].copy()


def check_table(table: pd.DataFrame) -> None:
    """Stop if the prepared table breaks a basic rule (keys, ranges, label)."""
    if table.duplicated(ENROLMENT_KEY).any():
        raise ValueError("Duplicate enrolment rows after preparation")
    if not table["outcome"].isin(["Success", "Fail", "Withdrawn"]).all():
        raise ValueError("Unknown outcome label")
    if not table["score_mean"].dropna().between(0, 100).all():
        raise ValueError("Score outside 0-100")
    if (table[["early_clicks", "recent_clicks", "pre_clicks"]] < 0).any().any():
        raise ValueError("Negative click count")
    for split_a, split_b in [("train", "validation"), ("train", "test")]:
        students_a = set(table.loc[table["split"] == split_a, "id_student"])
        students_b = set(table.loc[table["split"] == split_b, "id_student"])
        if students_a & students_b:
            raise ValueError(f"Student overlap between {split_a} and {split_b}")


def prepare_data() -> dict:
    """Run steps 1-4, write development.csv and heldout_test.csv, return the audit."""
    ensure_output_folders()
    settings = load_settings()

    table, audit = build_feature_table(settings)
    table, split_audit, purged_training = assign_splits(table, settings["data"])
    audit.update(split_audit)
    check_table(table)

    keep_columns = (
        ENROLMENT_KEY + MODEL_FEATURES[:-1] + AUDIT_COLUMNS
        + ["returning_learner", "split", "outcome", "adverse"]
    )
    keep_columns = list(dict.fromkeys(keep_columns))   # drop the repeated code_module

    development = table.loc[table["split"] != "test", keep_columns]
    heldout = table.loc[table["split"] == "test", keep_columns]
    development.to_csv(DEVELOPMENT_FILE, index=False)
    heldout.to_csv(HELDOUT_FILE, index=False)          # rule R8: separate file
    purged_training[keep_columns].to_csv(PURGED_TRAIN_FILE, index=False)   # 2013 rows only

    # Audit counts only (no test outcome statistics are computed here).
    audit["rows_per_split"] = {
        "train": int((development["split"] == "train").sum()),
        "validation": int((development["split"] == "validation").sum()),
        "test": int(len(heldout)),
    }
    # Training shares no student with later cohorts (R7); validation and test may.
    audit["students_shared_by_validation_and_test"] = len(
        set(development.loc[development["split"] == "validation", "id_student"]) & set(heldout["id_student"])
    )
    (OUTPUTS_DIR / "data_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit
