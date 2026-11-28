# TalentRoute: day-28 learner-support triage (OULAD)

Mouza Aldarmaki · MAAI7101 course project · Code: https://github.com/oj9o/TalentRoute-Final · Live demo: https://talent-route-final.vercel.app

On day 28, a support team lead with limited staff time decides who gets a tutor call, a short alert, or nothing. A classifier plans and ranks; outlier and change detectors are tested add-ons. Everything is scored on real outcomes.

**Read in this order:** [docs/final_report.md](docs/final_report.md) → [docs/project_definition.md](docs/project_definition.md) → [docs/leakage_controls.md](docs/leakage_controls.md) → [docs/data_dictionary.md](docs/data_dictionary.md).

## Run it

Needs [uv](https://docs.astral.sh/uv/) and [just](https://just.systems); Python 3.14 is pinned; no GPU or API keys.

```sh
just install          # uv sync
just pipeline         # download -> prepare -> eda -> run-baseline -> robustness -> specialists -> final-test -> app -> test
just app 300          # decision-support artifact: ranked worklist at 300 staff minutes per 100 learners
```

Rubric entry points: `just run-model` (fit, choose, freeze, validate), `just evaluate` (held-out 2014J), `just ablation`, `just sensitivity`, `just deep-dives`, `just app`.

`just pipeline` takes 1–2 minutes after the ~45 MB download; `just clean` keeps raw data, frozen models and fingerprints.

**Check the test result.** Frozen models ship in `outputs/models/` (SHA-256 in `frozen_choices.json`). `just verify-frozen` re-scores 2014J with them (no refit, no selection) and fails if any test result differs from `outputs/reference_hashes.json`; after `just pipeline`, `just check-outputs all` compares every result file. `select` never looks at 2014J.

## Code map (src/talentroute/)

| Layer | Module | Job |
|---|---|---|
| 1 | `data_download.py` | Fetch OULAD and verify SHA-256 checksums |
| 2 | `data_prepare.py` | Day-28 eligibility, features, labels, time-ordered split |
| 3 | `warning_layers.py` | Classifier, detectors, assessment rule, baseline rule |
| 3 | `model_selection.py` | Fit on train, choose on validation, freeze |
| 3 | `robustness.py` | Choice rules with 2013B-only or unpurged training (validation only) |
| 3 | `specialists.py` | Per-course models vs global models (validation only) |
| 3 | `scoring.py` | Apply the frozen layers to a cohort |
| 4 | `decision.py` | Plan calls vs alerts within the budget; fill the plan |
| 5 | `metrics.py` | ML and decision metrics, paired bootstrap |
| 5 | `analyses.py` | Baseline, ablation, sensitivity, deeper analyses, fairness |
| 5 | `final_test.py` | Held-out scoring with frozen choices |
| – | `eda.py`, `figures.py` | Charts |
| – | `simulator.py`, `cli.py` | Decision Simulator and command entry points |
| – | `reproducibility.py` | Check results against the shipped fingerprints |
| – | `settings.py`, `paths.py` | `configs/settings.toml` (all assumptions) and folders |

Outputs: `outputs/validation/` (2014B), `outputs/test/` (2014J), `outputs/checks/`, `outputs/figures/`. Demo: `demo/`.

**Data:** Kuzilek, Hlosta & Zdrahal (2015), *Open University Learning Analytics Dataset*, UCI ML Repository, doi:10.24432/C5KK69, CC BY 4.0.
