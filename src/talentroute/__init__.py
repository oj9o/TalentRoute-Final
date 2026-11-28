"""TalentRoute: day-28 learner-support triage on OULAD.

The package is organised as five layers that run in order:

    Layer 1  data_download.py     fetch + checksum the public OULAD files
    Layer 2  data_prepare.py      eligibility, decision-time features, temporal split
    Layer 3  warning_layers.py    classifier + outlier/change detectors (the "Swiss cheese")
             model_selection.py   pick models on VALIDATION only, then freeze them
    Layer 4  decision.py          turn warnings into calls / alerts under a staff budget
    Layer 5  metrics.py           ML metrics and decision metrics on real outcomes
             analyses.py          baseline, ablation, sensitivity, deeper analyses (validation)
             final_test.py        held-out scoring of 2014J with the frozen choices
             figures.py / eda.py  charts

Supporting modules: settings.py (reads configs/settings.toml), paths.py (folders),
cli.py (command-line entry points used by the Justfile).
"""
