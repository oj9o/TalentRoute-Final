"""ROBUSTNESS CHECK - would the frozen choices change under two data-timing alternatives?

Why this module exists
----------------------
Two known limits of the split are disclosed in docs/leakage_controls.md:
  1. 2013J outcomes did not yet exist on day 28 of 2014B, so a team in 2014 could
     not have trained on them before choosing a model for 2014B.
  2. The identity purge (rule R7) needs to know who appears in later cohorts.
This check re-applies the SAME pre-declared choice rules (settings.toml) with the
training data a team could really have had, and reports whether the same
classifier and detector win.

What it never does (leakage rules R8-R10):
  * It never reads the held-out 2014J file: inputs are development.csv
    (train + validation) and the purged 2013 training rows.
  * It never changes the frozen models or settings. Its output is a report
    (outputs/checks/selection_robustness.csv); no choice is made from it.

Note on the "no purge" variant: it puts back 2013 rows of students who also
appear in 2014B, so its validation scores are slightly optimistic. It answers
only "does the purge change which model wins?".
"""

import pandas as pd

from .model_selection import load_development, select_classifier, select_detector
from .paths import CHECKS_DIR, FROZEN_CHOICES_FILE, PURGED_TRAIN_FILE, ensure_output_folders
from .settings import load_settings


def training_variants(train: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The training sets compared, each built from 2013 data only.

    frozen setup       - what the frozen models were fitted on (2013B + 2013J, purged)
    2013B only         - only outcomes that existed by day 28 of 2014B
    no identity purge  - 2013B + 2013J with the purged rows put back
    """
    purged = pd.read_csv(PURGED_TRAIN_FILE)
    return {
        "frozen setup (2013B+2013J, purged)": train,
        "2013B only (labels known by 2014B day 28)": train.loc[train["code_presentation"] == "2013B"].reset_index(drop=True),
        "no identity purge (2013B+2013J, all rows)": pd.concat([train, purged], ignore_index=True),
    }


def run_robustness_check() -> dict:
    """Re-apply the classifier and detector choice rules for each training variant."""
    ensure_output_folders()
    settings = load_settings()
    train, validation = load_development()
    frozen = pd.read_json(FROZEN_CHOICES_FILE, typ="series")

    rows, summary = [], {}
    for variant, variant_train in training_variants(train).items():
        chosen_model, _, model_table = select_classifier(variant_train, validation, settings)
        detector, _ = select_detector(variant_train, validation, settings)
        for record in model_table.to_dict(orient="records"):
            rows.append({
                "training_variant": variant,
                "training_rows": len(variant_train),
                "classifier_candidate": record["model"],
                "validation_adverse_ap": record["adverse_ap"],
                "chosen_by_rule": record["chosen"],
                "detector_chosen": detector.kind,
            })
        summary[variant] = {
            "classifier": chosen_model,
            "detector": detector.kind,
            "same_as_frozen": chosen_model == frozen["classifier"] and detector.kind == frozen["detector"],
        }

    pd.DataFrame(rows).to_csv(CHECKS_DIR / "selection_robustness.csv", index=False)
    return summary
