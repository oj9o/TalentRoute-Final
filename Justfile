# TalentRoute - every step of the project, in the order it runs.
# Full run on a clean checkout:   just install && just pipeline

set shell := ["bash", "-euo", "pipefail", "-c"]

# Set up the Python 3.14 environment from uv.lock
install:
    uv sync

# Layer 1: fetch the public OULAD files and verify their checksums
download-data:
    uv run python -m talentroute download

# Layer 2: day-28 features, labels and the temporal split -> data/processed/
prepare-data:
    uv run python -m talentroute prepare

# Charts and summary tables on development data (train + validation)
eda:
    uv run python -m talentroute eda

# Layers 3-5 on development data: fit on train, choose on validation, freeze,
# then run baseline / ablation / sensitivity / deeper analyses on validation
run-baseline:
    uv run python -m talentroute select
    uv run python -m talentroute validate

# Score the 2014B validation cohort with the FROZEN models (no refitting):
# baseline, ablation, sensitivity and deeper-analysis tables -> outputs/validation/
validate:
    uv run python -m talentroute validate

# Validation-only robustness check: would the same models win with 2013B-only or
# unpurged training data? Report only; nothing is chosen from it. Never reads 2014J.
robustness:
    uv run python -m talentroute robustness

# Validation-only segment check: one logistic model per course (training-only
# eligibility, global fallback) vs the global models. Report only; never reads 2014J.
specialists:
    uv run python -m talentroute specialists

# Score the held-out 2014J cohort with the frozen choices (refuses if they changed)
final-test:
    uv run python -m talentroute final-test

# ---- Rubric entry points (each reuses the steps above) -------------------------

# Proposed system end-to-end (components + decision layer): fit, choose on
# validation, freeze, then score validation. Same steps as run-baseline.
run-model: run-baseline

# Full evaluation on the held-out 2014J cohort; writes every metric CSV to outputs/test/
evaluate: final-test

# Ablation: classifier vs rule vs each detector vs the combination, at equal staff time
ablation: validate evaluate
    @echo "Ablation -> outputs/test/policies.csv, outputs/test/policy_differences.csv, outputs/figures/test_policies.png"

# Sensitivity (budget, call length, alert cap, effect ratio) and stability
# (alternative training splits, validation only)
sensitivity: validate evaluate robustness
    @echo "Sensitivity -> outputs/{validation,test}/sensitivity.csv, outputs/figures/*_frontier.png, *_effect_ratio.png"
    @echo "Stability   -> outputs/checks/selection_robustness.csv"

# The three deeper analyses committed in the Intermediate report:
# cross-model reconciliation, challenge sets, segment-specific (course) analysis
deep-dives: validate evaluate specialists
    @echo "Reconciliation -> outputs/{validation,test}/reconciliation_by_course.csv, layer_escape.csv"
    @echo "Challenge sets -> outputs/{validation,test}/challenge_sets.csv, warned_profiles.csv"
    @echo "Segments       -> outputs/checks/module_specialists.csv, outputs/{validation,test}/segments.csv"

# Decision-support artifact (offline, no credentials): ranked worklist for a chosen budget
app budget="300":
    uv run python -m talentroute simulate {{budget}}

# Re-score 2014J with the SHIPPED frozen models in outputs/models/ - no refitting,
# no selection. final-test refuses to run if the model file or settings.toml hash changed;
# check-outputs then fails if any test result file differs from outputs/reference_hashes.json.
verify-frozen: download-data prepare-data final-test check-outputs

# Compare result files with the shipped fingerprints: scope = test (default) or all
check-outputs scope="test":
    uv run python -m talentroute check-outputs {{scope}}

# Unit and leakage tests
test:
    uv run pytest -q

# Everything, start to finish (about 1-2 minutes on a laptop after download)
pipeline: download-data prepare-data eda run-baseline robustness specialists final-test app test

# Decision Simulator: worklist for a chosen budget (staff minutes per 100 learners)
simulate budget="300":
    uv run python -m talentroute simulate {{budget}}

# Remove regenerated files (keeps raw data, outputs/models/ and outputs/reference_hashes.json)
clean:
    uv run python -m talentroute clean

# Remove the downloaded raw data too
clean-raw: clean
    rm -f data/raw/*.csv data/raw/*.zip data/raw/manifest.json
