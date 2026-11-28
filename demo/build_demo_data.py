"""Build the data files of the TalentRoute Decision Simulator (demo/index.html).

Reads ONLY result files that the pipeline already wrote (outputs/validation/,
outputs/test/, outputs/models/, outputs/data_audit.json); it fits nothing and
chooses nothing. Run from the project root after `just pipeline`:

    uv run python demo/build_demo_data.py
"""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
DEMO = ROOT / "demo"
OUTCOME_CODE = {"Success": 0, "Fail": 1, "Withdrawn": 2}


def cohort_arrays(scored: pd.DataFrame) -> dict:
    """One compact array per column the page needs, in the scored file's row order."""
    def rounded(column: str, digits: int) -> list:
        return [None if pd.isna(x) else round(float(x), digits) for x in scored[column]]

    modules = sorted(scored["code_module"].unique())       # courses present in this cohort
    return {
        "modules": modules,
        "m": scored["code_module"].map({m: i for i, m in enumerate(modules)}).astype(int).tolist(),
        "o": scored["outcome"].map(OUTCOME_CODE).astype(int).tolist(),
        "r": rounded("risk", 4), "rl": rounded("risk_low", 3), "rh": rounded("risk_high", 3),
        "rule": rounded("rule_priority", 5), "det": rounded("detector_pct", 4), "chg": rounded("change_pct", 4),
        "df": scored["detector_flag"].astype(int).tolist(),
        "cf": scored["change_flag"].astype(int).tolist(),
        "af": scored["assessment_flag"].astype(int).tolist(),
        "ina": scored["days_since_active"].astype(int).tolist(),             # days since last activity
        "miss": scored["assessments_missed"].astype(int).tolist(),           # due assessments missed
        "sc": [None if pd.isna(x) else int(round(float(x))) for x in scored["score_mean"]],
        "prev": scored["num_of_prev_attempts"].astype(int).tolist(),
        "act": scored["active_days"].astype(int).tolist(),
    }


def records(path: Path) -> list:
    """A result CSV as a list of rows, numbers rounded to 4 decimals (NaN -> null)."""
    table = pd.read_csv(path).round(4)
    return json.loads(table.to_json(orient="records"))


def summary() -> dict:
    """Headline tables shown beside the simulator."""
    cohorts = {}
    for name in ["validation", "test"]:
        folder = OUT / name
        cohorts[name] = {
            "ml": records(folder / "ml_metrics.csv"),
            "diff": records(folder / "policy_differences.csv"),
            "escape": records(folder / "layer_escape.csv"),
            "challenge": records(folder / "challenge_sets.csv"),
            "unc": records(folder / "uncertainty.csv"),
        }
    selection = {
        "classifier": records(OUT / "validation" / "selection_classifier.csv"),
        "detector": records(OUT / "validation" / "selection_detector.csv"),
    }
    return {
        **cohorts,
        "selection": selection,
        "audit": json.loads((OUT / "data_audit.json").read_text()),
        "record": json.loads((OUT / "test" / "test_run_record.json").read_text()),
    }


def main() -> None:
    for name in ["validation", "test"]:
        scored = pd.read_csv(OUT / name / "scored_cohort.csv")
        (DEMO / f"{name}.json").write_text(json.dumps(cohort_arrays(scored), separators=(",", ":")))
    (DEMO / "summary.json").write_text(json.dumps(summary(), indent=1))
    print(f"Demo data written to {DEMO}")


if __name__ == "__main__":
    main()
