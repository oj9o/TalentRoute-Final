"""REPRODUCIBILITY CHECK - prove that a re-run gives byte-identical result files.

Why this module exists
----------------------
The report quotes numbers from the CSV/JSON files in outputs/. A reader (or a
grader) should be able to re-run the project and confirm that the SAME files
come out, not just similar ones. This module keeps a list of SHA-256
fingerprints of the shipped result files (outputs/reference_hashes.json) and
compares a fresh run against it.

    python -m talentroute check-outputs        compare outputs/test/ only
    python -m talentroute check-outputs all    also outputs/validation/ and outputs/checks/

`just verify-frozen` calls the first form after re-scoring 2014J with the shipped
frozen models, and fails if any test file drifts.

What it never does: it never changes a model, a setting or a result. It only
reads files and reports whether they match. It extends leakage rule R11 (the
test step refuses to run if the frozen models or settings changed) from the
inputs of the test step to its outputs.

The reference fingerprints were taken from a clean `just pipeline` run in the
locked environment (uv.lock: Python 3.14.7, pandas 2.3.3, numpy 2.5.4,
scikit-learn 1.9.1, scipy 1.18.1). A different library version can change the
last digits of floating-point results, so a mismatch outside that environment
is reported with that hint.
"""

import json
from pathlib import Path

from .data_download import sha256_of
from .paths import CHECKS_DIR, OUTPUTS_DIR, TEST_DIR, VALIDATION_DIR

REFERENCE_FILE = OUTPUTS_DIR / "reference_hashes.json"
LOCKED_ENVIRONMENT = "uv.lock: Python 3.14.7, pandas 2.3.3, numpy 2.5.4, scikit-learn 1.9.1, scipy 1.18.1"

# Which result folders each scope covers.
SCOPES = {"test": [TEST_DIR], "all": [TEST_DIR, VALIDATION_DIR, CHECKS_DIR]}


def fingerprint_results(folders: list[Path]) -> dict[str, str]:
    """Return {path relative to outputs/: SHA-256} for every CSV and JSON file in `folders`."""
    hashes = {}
    for folder in folders:
        for file in sorted(folder.glob("*")):
            if file.suffix in {".csv", ".json"}:
                hashes[file.relative_to(OUTPUTS_DIR).as_posix()] = sha256_of(file)
    return hashes


def write_reference(reference_file: Path = REFERENCE_FILE) -> dict:
    """Save fingerprints of the current outputs/test and outputs/validation files.

    Run only on outputs produced by `just pipeline` in the locked environment.
    """
    record = {
        "produced_by": "just pipeline (clean run)",
        "environment": LOCKED_ENVIRONMENT,
        "files": fingerprint_results(SCOPES["all"]),
    }
    reference_file.write_text(json.dumps(record, indent=2) + "\n")
    return record


def compare_with_reference(scope: str = "test", reference_file: Path = REFERENCE_FILE) -> list[str]:
    """Return a list of problems (empty list = every file in `scope` is byte-identical)."""
    reference = json.loads(reference_file.read_text())["files"]
    current = fingerprint_results(SCOPES[scope])
    prefixes = tuple(folder.relative_to(OUTPUTS_DIR).as_posix() + "/" for folder in SCOPES[scope])
    expected = {name: digest for name, digest in reference.items() if name.startswith(prefixes)}

    problems = [f"missing: {name}" for name in sorted(set(expected) - set(current))]
    problems += [f"not in reference: {name}" for name in sorted(set(current) - set(expected))]
    problems += [f"changed: {name}" for name in sorted(set(expected) & set(current))
                 if expected[name] != current[name]]
    return problems


def check_outputs(scope: str = "test") -> str:
    """CLI step: compare, print a verdict, and exit with code 1 if anything drifted."""
    problems = compare_with_reference(scope)
    if not problems:
        checked = len(fingerprint_results(SCOPES[scope]))
        return f"OK: all {checked} result files in scope '{scope}' are byte-identical to outputs/reference_hashes.json"
    lines = "\n  ".join(problems)
    raise SystemExit(f"Output drift in scope '{scope}':\n  {lines}\n"
                     f"Hint: the reference was produced in the locked environment ({LOCKED_ENVIRONMENT}). "
                     f"Run through `just` (uv run) so that environment is used.")
