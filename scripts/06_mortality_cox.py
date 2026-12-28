"""Step 6. Response axes and mortality within each development cohort (Fig. 4a, Extended Data Fig. 3).

Reads   <data>/<cohort>/cohort.csv and <results>/scores/<cohort>.csv
Writes  <results>/mortality_cox.csv

Run from the repository root:
    conda run -n tmoss python scripts/06_mortality_cox.py data results --jobs 8
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tmoss.design import DEMOGRAPHICS, DEVELOPMENT_COHORTS, full_adjustment
from tmoss.models import all_axes, fit_cox, read_table, scenario_data

OUTCOMES = {"all_cause": ("death_time", "death"), "cvd": ("cvd_death_time", "cvd_death")}


def fit_axis(cohort, signal, background, component, participants, scores):
    data = scenario_data(participants, scores, signal, background)
    adjustments = {"demographics": DEMOGRAPHICS, "full": full_adjustment(background)}
    return [
        {"outcome": outcome, "adjustment": adjustment, "cohort": cohort, "signal": signal,
         "background": background, "component": component,
         **fit_cox(data, time, event, component, covariates)}
        for outcome, (time, event) in OUTCOMES.items()
        for adjustment, covariates in adjustments.items()
    ]


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("data", type=Path)
parser.add_argument("results", type=Path)
parser.add_argument("--jobs", type=int, default=1)
args = parser.parse_args()

tasks = []
for cohort in DEVELOPMENT_COHORTS:
    participants = read_table(args.data / cohort / "cohort.csv")
    scores = read_table(args.results / "scores" / f"{cohort}.csv")
    tasks += [delayed(fit_axis)(cohort, *axis, participants, scores) for axis in all_axes()]
rows = [row for fitted in Parallel(n_jobs=args.jobs)(tasks) for row in fitted]
table = pd.DataFrame(rows).rename(columns={"beta": "log_hr", "ratio": "hr"})
table.to_csv(args.results / "mortality_cox.csv", index=False)
print(f"{table.p.notna().sum()} of {len(table)} Cox models estimated")
