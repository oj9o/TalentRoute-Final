"""Command-line entry points. Each Justfile recipe calls exactly one of these.

    python -m talentroute download      Layer 1
    python -m talentroute prepare       Layer 2
    python -m talentroute eda           EDA charts (development data only)
    python -m talentroute select        Layer 3: fit on train, choose on validation, freeze
    python -m talentroute robustness    Would the choices change with 2013B-only or unpurged training? (validation only)
    python -m talentroute specialists   One model per course vs the global models (validation only)
    python -m talentroute validate      Layer 5: all analyses on validation + charts
    python -m talentroute final-test    Layer 5: held-out scoring with frozen choices + charts
    python -m talentroute check-outputs Reproducibility: compare result files with outputs/reference_hashes.json
    python -m talentroute simulate 300  Decision Simulator for a given budget
    python -m talentroute clean         remove generated files
"""

import argparse
import json
import os

from .paths import FIGURES_DIR, TEST_DIR, VALIDATION_DIR

# joblib (used by scikit-learn) prints a UserWarning when it cannot count physical
# CPU cores, which is common in containers. It then uses the logical core count, so
# setting that count explicitly changes nothing in the results and keeps runs warning-free.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))


def step_download() -> None:
    """Layer 1: fetch OULAD and verify its checksums."""
    from .data_download import download_data
    print(download_data())


def step_prepare() -> None:
    """Layer 2: build day-28 features, labels and the split files."""
    from .data_prepare import prepare_data
    print(json.dumps(prepare_data(), indent=2))


def step_eda() -> None:
    """EDA tables and charts on development data only."""
    from .eda import run_eda
    print(run_eda())


def step_select() -> None:
    """Layer 3: fit on train, choose on validation, freeze."""
    from .model_selection import select_and_freeze
    print(json.dumps(select_and_freeze(), indent=2))


def step_robustness() -> None:
    """Validation-only check: would the choices change with other training data?"""
    from .robustness import run_robustness_check
    print(json.dumps(run_robustness_check(), indent=2))


def step_specialists() -> None:
    """Validation-only check: do course specialists beat the global models?"""
    from .specialists import run_specialist_check
    print(run_specialist_check().to_string(index=False))


def step_validate() -> None:
    """Layer 5: every analysis and chart on the validation cohort."""
    from .analyses import run_validation
    from .figures import all_result_figures
    print(json.dumps(run_validation(), indent=2))
    all_result_figures(VALIDATION_DIR, FIGURES_DIR, "validation 2014B", "validation")


def step_final_test() -> None:
    """Layer 5: score the held-out 2014J cohort with the frozen choices."""
    from .final_test import run_final_test
    from .figures import all_result_figures
    print(json.dumps(run_final_test(), indent=2))
    all_result_figures(TEST_DIR, FIGURES_DIR, "held-out test 2014J", "test")


def step_check_outputs(scope: str) -> None:
    """Compare result files with the shipped SHA-256 fingerprints."""
    from .reproducibility import check_outputs
    print(check_outputs(scope))


def step_clean() -> None:
    """Delete regenerated files. Kept: raw data, the shipped frozen models
    (outputs/models/) and the reference fingerprints (outputs/reference_hashes.json),
    so `just verify-frozen` and `just check-outputs` still work after a clean."""
    import shutil
    from .paths import CHECKS_DIR, FIGURES_DIR, OUTPUTS_DIR, PROCESSED_DIR, TEST_DIR, VALIDATION_DIR
    for folder in [PROCESSED_DIR, VALIDATION_DIR, TEST_DIR, FIGURES_DIR, CHECKS_DIR]:
        shutil.rmtree(folder, ignore_errors=True)
    for file in OUTPUTS_DIR.glob("*"):
        if file.is_file() and file.name != "reference_hashes.json":
            file.unlink()
    print("Removed data/processed/ and regenerated outputs "
          "(kept: raw data, outputs/models/, outputs/reference_hashes.json)")


def step_simulate(budget: float) -> None:
    """Decision Simulator: print the worklist for a staff budget."""
    from .simulator import simulate
    print(simulate(budget))


def main() -> None:
    """Read the step name from the command line and run that step."""
    parser = argparse.ArgumentParser(prog="talentroute", description="TalentRoute pipeline steps")
    parser.add_argument("step", choices=["download", "prepare", "eda", "select", "robustness", "specialists", "validate",
                                         "final-test", "check-outputs", "simulate", "clean"])
    parser.add_argument("option", nargs="?", default=None,
                        help="simulate: staff minutes per 100 learners (default 300); "
                             "check-outputs: 'test' (default) or 'all'")
    args = parser.parse_args()

    steps = {
        "download": step_download,
        "prepare": step_prepare,
        "eda": step_eda,
        "select": step_select,
        "robustness": step_robustness,
        "specialists": step_specialists,
        "validate": step_validate,
        "final-test": step_final_test,
        "clean": step_clean,
    }
    if args.step == "simulate":
        step_simulate(float(args.option or 300))
    elif args.step == "check-outputs":
        step_check_outputs(args.option or "test")
    else:
        steps[args.step]()
