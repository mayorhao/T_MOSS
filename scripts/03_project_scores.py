"""Step 3. Project the responses of one cohort onto the published response axes.

Smoothing, axes and score scaling are fixed; nothing is re-estimated, so the
same step applies to development, external and new cohorts.

Reads   <data>/<cohort>/cohort.csv and <results>/responses/<cohort>/
Writes  <results>/scores/<cohort>.csv and <cohort>_eligibility.csv

Run from the repository root:
    conda run -n tmoss python scripts/03_project_scores.py data results --cohort mgh
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tmoss.axes import ResponseAxes, eligible_curves
from tmoss.design import COMPONENTS, SCENARIOS
from tmoss.models import read_table

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("data", type=Path)
parser.add_argument("results", type=Path)
parser.add_argument("--cohort", required=True)
parser.add_argument("--axes", type=Path, default=Path(__file__).resolve().parents[1] / "response_axes")
args = parser.parse_args()

axes = ResponseAxes(args.axes)
cohort = read_table(args.data / args.cohort / "cohort.csv")
scores, eligibility = [], []
for signal, background in SCENARIOS:
    responses = read_table(args.results / "responses" / args.cohort / f"{signal}_{background}.csv")
    record_ids, n_events, curves, counts = eligible_curves(responses, cohort, signal)
    eligibility.append({"signal": signal, "background": background, **counts})
    if len(curves):
        table = pd.DataFrame(axes.project(curves, signal, background), columns=COMPONENTS)
        table.insert(0, "n_events", n_events)
        table.insert(0, "background", background)
        table.insert(0, "signal", signal)
        table.insert(0, "record_id", record_ids)
        scores.append(table)

output = args.results / "scores"
output.mkdir(parents=True, exist_ok=True)
pd.concat(scores).to_csv(output / f"{args.cohort}.csv", index=False)
eligibility = pd.DataFrame(eligibility)
eligibility.to_csv(output / f"{args.cohort}_eligibility.csv", index=False)
print(eligibility.to_string(index=False))
