#!/usr/bin/env bash
# Run all analysis steps on synthetic data. Replaces demo/data and demo/results.
#
# Run from the repository root:
#     bash demo/run_demo.sh [jobs]
#
# The environment names can be changed with TMOSS_ENV and TMOSS_R_ENV.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
jobs="${1:-4}"
python_env() { conda run --no-capture-output -n "${TMOSS_ENV:-tmoss}" python "$@"; }
r_env() { conda run --no-capture-output -n "${TMOSS_R_ENV:-tmoss-r}" Rscript "$@"; }
data=demo/data
results=demo/results

rm -rf "$data" "$results"
python_env demo/make_demo_data.py
python_env scripts/01_extract_responses.py "$data" "$results" --cohort example --jobs 2
python_env scripts/02_fit_response_axes.py "$data" "$results" --jobs "$jobs" --bootstraps 100
for cohort in shhs mros mesa sof mgh; do
    python_env scripts/03_project_scores.py "$data" "$results" --cohort "$cohort"
done
python_env scripts/04_response_similarity.py "$data" "$results"
python_env scripts/05_sleep_metric_correlations.py "$data" "$results"
python_env scripts/06_mortality_cox.py "$data" "$results" --jobs "$jobs"
python_env scripts/07_mortality_secondary_cox.py "$data" "$results" --jobs "$jobs"
r_env scripts/08_mortality_meta_analysis.R "$results"
python_env scripts/09_mortality_replication.py "$data" "$results"
python_env scripts/10_prevalent_disease.py "$data" "$results" --jobs "$jobs"
python_env scripts/11_incident_disease.py "$data" "$results" --jobs "$jobs"
r_env scripts/12_incremental_prediction.R "$data" "$results" "$jobs"
python_env demo/check_demo.py
