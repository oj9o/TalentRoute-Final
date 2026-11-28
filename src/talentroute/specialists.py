"""SEGMENT CHECK - would one model per course beat the global models? (validation only)

Why this module exists
----------------------
The Intermediate report committed to a segment-specific analysis: "evaluate
module specialists versus global logistic and flexible models, including
per-course metrics, training-only eligibility and fallback". This module does
exactly that, on the 2014B validation cohort.

How it works
------------
  1. Global models: the three pre-declared classifier candidates (logistic and
     two boosting models) are fitted on ALL training rows, as in selection.
  2. Eligibility, decided from TRAINING rows only: a course gets its own
     specialist when its training rows reach `min_group_n` and every outcome
     (Success, Fail, Withdrawn) has at least `min_group_adverse` rows there.
     These are the same minimum-sample guards used for every group analysis
     (settings.toml, [analysis]); no new setting is introduced.
  3. Specialist: a logistic regression fitted on that course's training rows.
  4. Fallback: a course that is not eligible (for example CCC, which has no
     training rows) uses the global logistic model.
  5. Every model is scored on the validation rows of each course; the last row
     scores the specialist-with-fallback combination on the whole cohort.

What it never does (leakage rules R8-R10):
  * It never reads the held-out 2014J file.
  * It never changes the frozen models, settings or choices. Its output is a
    report (outputs/checks/module_specialists.csv); nothing is chosen from it.
"""

import pandas as pd

from .metrics import score_metrics
from .model_selection import load_development
from .paths import CHECKS_DIR, ensure_output_folders
from .settings import load_settings
from .warning_layers import OUTCOME_CLASSES, adverse_risk, make_classifier


def eligible_courses(train: pd.DataFrame, settings: dict) -> dict[str, str]:
    """Return {course: "specialist" | reason for fallback}, from TRAINING rows only."""
    min_rows = settings["analysis"]["min_group_n"]
    min_per_outcome = settings["analysis"]["min_group_adverse"]
    counts = train.groupby(["code_module", "outcome"]).size().unstack(fill_value=0)
    decision = {}
    for course in sorted(counts.index):
        per_outcome = counts.loc[course].reindex(OUTCOME_CLASSES, fill_value=0)
        if per_outcome.sum() < min_rows:
            decision[course] = f"fallback: fewer than {min_rows} training rows"
        elif per_outcome.min() < min_per_outcome:
            decision[course] = f"fallback: an outcome has fewer than {min_per_outcome} training rows"
        else:
            decision[course] = "specialist"
    return decision


def fit_on_training(train: pd.DataFrame, name: str, settings: dict):
    """Fit one pre-declared candidate on the training rows it is given."""
    return make_classifier(name, settings, settings["project"]["seed"]).fit(train, train["outcome"])


def run_specialist_check() -> pd.DataFrame:
    """Compare course specialists (with global fallback) against the global models on validation."""
    ensure_output_folders()
    settings = load_settings()
    train, validation = load_development()
    candidates = settings["classifier"]["candidates"]          # logistic first, then the flexible models

    # 1. Global models on all training rows.
    global_models = {name: fit_on_training(train, name, settings) for name in candidates}
    global_risk = {name: adverse_risk(model, validation) for name, model in global_models.items()}

    # 2-4. Eligibility from training rows; specialist or global-logistic fallback.
    eligibility = eligible_courses(train, settings)
    # .copy(): without it, pandas 2.x would share memory with the global risk array,
    # and writing specialist risks below would silently overwrite the global column.
    combined_risk = pd.Series(global_risk["logistic"].copy(), index=validation.index)
    rows = []
    for course in sorted(validation["code_module"].unique()):
        in_course = (validation["code_module"] == course).to_numpy()
        status = eligibility.get(course, "fallback: no training rows (unseen course)")
        course_train = train.loc[train["code_module"] == course]
        if status == "specialist":
            specialist = fit_on_training(course_train, "logistic", settings)
            combined_risk[in_course] = adverse_risk(specialist, validation.loc[in_course])
        adverse = validation.loc[in_course, "adverse"].to_numpy()
        row = {
            "course": course,
            "training_rows": len(course_train),
            "validation_rows": int(in_course.sum()),
            "validation_adverse_rate": round(float(adverse.mean()), 4),
            "model_used": status,
        }
        for name in candidates:
            row[f"ap_global_{name}"] = round(score_metrics(adverse, global_risk[name][in_course])["adverse_ap"], 4)
        row["ap_specialist_or_fallback"] = round(score_metrics(adverse, combined_risk[in_course].to_numpy())["adverse_ap"], 4)
        rows.append(row)

    # 5. Whole cohort: does the combination beat the global models overall?
    adverse = validation["adverse"].to_numpy()
    overall = {
        "course": "all courses",
        "training_rows": len(train),
        "validation_rows": len(validation),
        "validation_adverse_rate": round(float(adverse.mean()), 4),
        "model_used": "specialists where eligible, global logistic elsewhere",
    }
    for name in candidates:
        overall[f"ap_global_{name}"] = round(score_metrics(adverse, global_risk[name])["adverse_ap"], 4)
    overall["ap_specialist_or_fallback"] = round(score_metrics(adverse, combined_risk.to_numpy())["adverse_ap"], 4)
    rows.append(overall)

    table = pd.DataFrame(rows)
    table.to_csv(CHECKS_DIR / "module_specialists.csv", index=False)
    return table
