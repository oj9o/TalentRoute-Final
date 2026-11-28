"""Tests for the read-only reproducibility check (src/talentroute/reproducibility.py).

The first two take the shipped fingerprint file, tamper with a COPY of it in a
temporary folder, and confirm the checker notices. The last one runs a small
slice of the pipeline twice and checks that the output is identical.
"""

import json

import pytest

from talentroute.paths import DEVELOPMENT_FILE, OUTPUTS_DIR
from talentroute.reproducibility import REFERENCE_FILE, compare_with_reference


def _shipped_reference() -> dict:
    if not REFERENCE_FILE.exists():
        pytest.skip("outputs/reference_hashes.json not present")
    return json.loads(REFERENCE_FILE.read_text())


def test_checker_reports_a_changed_result_file(tmp_path):
    reference = _shipped_reference()
    present = [n for n in reference["files"] if n.startswith("test/") and (OUTPUTS_DIR / n).exists()]
    if not present:
        pytest.skip("no test result files yet (run `just final-test` first)")
    name = present[0]
    reference["files"][name] = "0" * 64                       # pretend the file used to be different
    tampered = tmp_path / "reference.json"
    tampered.write_text(json.dumps(reference))
    assert f"changed: {name}" in compare_with_reference("test", tampered)


def test_checker_reports_a_missing_result_file(tmp_path):
    reference = _shipped_reference()
    reference["files"]["test/does_not_exist.csv"] = "0" * 64  # a file the run did not produce
    tampered = tmp_path / "reference.json"
    tampered.write_text(json.dumps(reference))
    assert "missing: test/does_not_exist.csv" in compare_with_reference("test", tampered)


@pytest.mark.skipif(not DEVELOPMENT_FILE.is_file(), reason="run `just prepare-data` first")
def test_small_pipeline_run_is_deterministic():
    """A small end-to-end run (fit -> score -> plan -> fill) gives identical output twice.

    Uses 2,000 training rows and 1,000 validation rows so it stays fast; both a
    linear and a tree-based candidate are fitted with the project seed.
    """
    import numpy as np

    from talentroute.decision import choose_plan, fill_plan
    from talentroute.model_selection import load_development
    from talentroute.settings import load_settings
    from talentroute.warning_layers import adverse_risk, make_classifier

    settings = load_settings()
    train, validation = load_development()
    train, validation = train.sample(2000, random_state=0), validation.head(1000)

    def small_run(name):
        model = make_classifier(name, settings, settings["project"]["seed"]).fit(train, train["outcome"])
        risk = adverse_risk(model, validation)
        plan = choose_plan(risk, settings["budget"], settings["effects"])
        return risk, plan, fill_plan(risk, plan)

    for name in settings["classifier"]["candidates"][:2]:
        first, second = small_run(name), small_run(name)
        assert np.array_equal(first[0], second[0])
        assert first[1] == second[1]
        assert np.array_equal(first[2], second[2])
