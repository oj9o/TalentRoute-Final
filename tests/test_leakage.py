"""Leakage tests: each test checks one rule from docs/leakage_controls.md."""

import re
from pathlib import Path

import pandas as pd
import pytest

from talentroute import data_prepare
from talentroute.data_prepare import AUDIT_COLUMNS, MODEL_FEATURES
from talentroute.paths import DEVELOPMENT_FILE, HELDOUT_FILE

SOURCE = Path(data_prepare.__file__).parent


def test_only_final_test_reads_heldout_file():
    """R8: no module except final_test.py (and paths/data_prepare, which define/write it) mentions the test file."""
    allowed = {"paths.py", "data_prepare.py", "final_test.py"}
    for module in SOURCE.glob("*.py"):
        if module.name in allowed:
            continue
        text = module.read_text(encoding="utf-8")
        assert "HELDOUT_FILE" not in text and "heldout_test" not in text, module.name


def test_data_prepare_only_writes_heldout_file():
    """data_prepare writes the test file but never reads it back."""
    text = (SOURCE / "data_prepare.py").read_text(encoding="utf-8")
    assert not re.search(r"read_csv\(\s*HELDOUT_FILE", text)


def test_model_features_exclude_outcomes_dates_and_demographics():
    """R4, R5, R6: label, unregistration date, IDs and demographics are not model inputs."""
    forbidden = {"final_result", "outcome", "adverse", "date_unregistration", "id_student",
                 "code_presentation", "split", *AUDIT_COLUMNS}
    assert forbidden.isdisjoint(MODEL_FEATURES)


def test_engagement_stops_at_cutoff(tmp_path, monkeypatch):
    """R2: clicks after day 28 are ignored; pre-course clicks are kept separately."""
    key = {"code_module": "AAA", "code_presentation": "2013J", "id_student": 1}
    pd.DataFrame([
        {**key, "id_site": 1, "date": -5, "sum_click": 3},
        {**key, "id_site": 1, "date": 10, "sum_click": 4},
        {**key, "id_site": 2, "date": 20, "sum_click": 5},
        {**key, "id_site": 2, "date": 40, "sum_click": 1000},   # after the decision: must be ignored
    ]).to_csv(tmp_path / "studentVle.csv", index=False)
    pd.DataFrame({"id_site": [1, 2], "activity_type": ["page", "quiz"]}).to_csv(tmp_path / "vle.csv", index=False)
    monkeypatch.setattr(data_prepare, "RAW_DIR", tmp_path)

    row = data_prepare.engagement_features(cutoff_day=28, early_window_end=14).iloc[0]
    assert row["pre_clicks"] == 3
    assert row["early_clicks"] == 4
    assert row["recent_clicks"] == 5
    assert row["last_active_day"] == 20
    assert row["active_days"] == 2


def test_scores_need_time_to_arrive(tmp_path, monkeypatch):
    """R3: only non-exam, non-banked submissions by day 28 - delay are used."""
    key = {"code_module": "AAA", "code_presentation": "2013J"}
    pd.DataFrame([
        {**key, "id_assessment": 1, "assessment_type": "TMA", "date": 19, "weight": 10},
        {**key, "id_assessment": 2, "assessment_type": "TMA", "date": 26, "weight": 10},
        {**key, "id_assessment": 3, "assessment_type": "Exam", "date": 20, "weight": 100},
    ]).to_csv(tmp_path / "assessments.csv", index=False)
    pd.DataFrame([
        {"id_assessment": 1, "id_student": 1, "date_submitted": 18, "is_banked": 0, "score": 80},
        {"id_assessment": 2, "id_student": 1, "date_submitted": 25, "is_banked": 0, "score": 10},  # too late to be known
        {"id_assessment": 3, "id_student": 1, "date_submitted": 20, "is_banked": 0, "score": 5},   # exam: excluded
        {"id_assessment": 1, "id_student": 2, "date_submitted": 5, "is_banked": 1, "score": 99},   # banked: excluded
    ]).to_csv(tmp_path / "studentAssessment.csv", index=False)
    monkeypatch.setattr(data_prepare, "RAW_DIR", tmp_path)

    scores, due = data_prepare.assessment_features(cutoff_day=28, score_delay_days=7)
    student_1 = scores.set_index("id_student").loc[1]
    assert student_1["score_mean"] == 80
    assert 2 not in set(scores["id_student"])
    assert int(due["assessments_due"].iloc[0]) == 1     # only assessment 1 is due by day 21


@pytest.mark.skipif(not DEVELOPMENT_FILE.is_file(), reason="run `just prepare-data` first")
def test_prepared_splits_are_separated():
    """R7: development holds no test cohort; no training student reappears later."""
    development = pd.read_csv(DEVELOPMENT_FILE)
    heldout = pd.read_csv(HELDOUT_FILE)
    assert set(development["code_presentation"]) == {"2013B", "2013J", "2014B"}
    assert set(heldout["code_presentation"]) == {"2014J"}
    train_students = set(development.loc[development["split"] == "train", "id_student"])
    later_students = set(development.loc[development["split"] == "validation", "id_student"]) | set(heldout["id_student"])
    assert not train_students & later_students


def test_every_fit_uses_training_rows():
    """R9: every .fit( call in the package receives training rows (or a bootstrap sample of them)."""
    allowed_first_argument = {"train", "sample", "engagement"}
    for module in SOURCE.glob("*.py"):
        for line in module.read_text(encoding="utf-8").splitlines():
            if ".fit(" not in line:
                continue
            argument = line.split(".fit(", 1)[1].split(",")[0].split(")")[0].strip()
            assert argument in allowed_first_argument, f"{module.name}: {line.strip()}"
    selection = (SOURCE / "model_selection.py").read_text(encoding="utf-8")
    # The bootstrap sample is drawn from training rows only.
    assert "sample = train.iloc[" in selection
    # The detector's `engagement` array is built from its `train_rows` argument.
    layers = (SOURCE / "warning_layers.py").read_text(encoding="utf-8")
    assert "engagement = train_rows[ENGAGEMENT_FEATURES]" in layers


def test_robustness_variants_use_2013_training_rows_only():
    """The robustness check only re-trains on 2013 data (no validation or test rows)."""
    from talentroute.model_selection import load_development
    from talentroute.paths import PURGED_TRAIN_FILE
    from talentroute.robustness import training_variants

    if not PURGED_TRAIN_FILE.exists():
        pytest.skip("run `just prepare-data` first")
    train, _ = load_development()
    variants = training_variants(train)
    for name, rows in variants.items():
        assert set(rows["code_presentation"]) <= {"2013B", "2013J"}, name
        assert set(rows["split"]) == {"train"}, name
    assert set(variants["2013B only (labels known by 2014B day 28)"]["code_presentation"]) == {"2013B"}


def test_specialist_eligibility_comes_from_training_rows_only():
    """Intermediate commitment 3: a course gets a specialist only if its TRAINING rows pass the guards."""
    from talentroute.settings import load_settings
    from talentroute.specialists import eligible_courses

    settings = load_settings()
    per_outcome = max(settings["analysis"]["min_group_adverse"], settings["analysis"]["min_group_n"] // 3 + 1)
    train = pd.DataFrame({
        "code_module": ["BIG"] * (per_outcome * 3) + ["SMALL"] * 3 + ["SKEWED"] * (per_outcome * 3),
        "outcome": ["Success", "Fail", "Withdrawn"] * per_outcome + ["Success", "Fail", "Withdrawn"]
                   + ["Success"] * (per_outcome * 3),
    })
    decision = eligible_courses(train, settings)
    assert decision["BIG"] == "specialist"
    assert decision["SMALL"].startswith("fallback")
    assert decision["SKEWED"].startswith("fallback")
