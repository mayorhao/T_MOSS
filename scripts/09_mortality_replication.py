"""Step 9. External replication of the mortality-associated axes in MGH (Fig. 4a).

Axes with q < 0.05 for all-cause mortality in the development cohorts are
tested in MGH with the same model. An axis replicates when the external
q < 0.05 and the direction of effect agrees.

Reads   <results>/mortality_meta.csv, <data>/mgh/cohort.csv and <results>/scores/mgh.csv
Writes  <results>/mortality_replication.csv

Run from the repository root:
    conda run -n tmoss python scripts/09_mortality_replication.py data results
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tmoss.design import EXTERNAL_COHORT, MIN_CASES, full_adjustment
from tmoss.models import fit_cox, read_table, scenario_data

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("data", type=Path)
parser.add_argument("results", type=Path)
args = parser.parse_args()

meta = pd.read_csv(args.results / "mortality_meta.csv")
cohort = read_table(args.data / EXTERNAL_COHORT / "cohort.csv")
scores = read_table(args.results / "scores" / f"{EXTERNAL_COHORT}.csv")

selected = meta[meta.outcome.eq("all_cause") & meta.adjustment.eq("full") & meta.q.lt(0.05)]
rows = []
for axis in selected.itertuples():
    covariates = full_adjustment(axis.background)
    data = scenario_data(cohort, scores, axis.signal, axis.background).dropna(subset=covariates)
    rows.append({
        "signal": axis.signal, "background": axis.background, "component": axis.component,
        "development_hr": axis.hr, "development_q": axis.q,
        **fit_cox(data, "death_time", "death", axis.component, covariates),
    })
table = pd.DataFrame(rows).rename(columns={"beta": "log_hr", "ratio": "hr"})

# Correct over every selected axis; an axis that cannot be estimated counts as p = 1.
estimable = table.p.notna() & ~table.fit_warning & table.n_events.gt(MIN_CASES)
table["q"] = pd.Series(false_discovery_control(table.p.where(estimable, 1.0))).where(estimable)
table["same_direction"] = np.sign(table.log_hr).eq(np.sign(np.log(table.development_hr)))
table["replicated"] = table.q.lt(0.05) & table.same_direction
table.to_csv(args.results / "mortality_replication.csv", index=False)
print(f"{table.same_direction.sum()} of {len(table)} axes have the same direction; {table.replicated.sum()} replicated")
