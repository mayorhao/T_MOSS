"""Step 11. Response axes and incident disease in MGH (Fig. 6a,b).

Follow-up starts 7 days after polysomnography and excludes participants who
already had the diagnosis.

Reads   <data>/mgh/cohort.csv, incident_phecodes.csv, phecodes.csv and <results>/scores/mgh.csv
Writes  <results>/incident_disease.csv

Run from the repository root:
    conda run -n tmoss python scripts/11_incident_disease.py data results --jobs 16
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import false_discovery_control

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tmoss.design import APNEA_PHECODES, EXTERNAL_COHORT, MIN_CASES, full_adjustment
from tmoss.models import all_axes, fit_cox, read_table, scenario_data

MIN_INCIDENCE = 0.015  # events / participants at risk


def fit_axis(signal, background, component, participants, scores, phecodes):
    covariates = full_adjustment(background)
    data = scenario_data(participants, scores, signal, background).dropna(subset=covariates)
    return [
        {"signal": signal, "background": background, "component": component, "phecode": phecode,
         **fit_cox(data[[f"{phecode}_time", f"{phecode}_event", component, *covariates]],
                   f"{phecode}_time", f"{phecode}_event", component, covariates)}
        for phecode in phecodes
    ]


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("data", type=Path)
parser.add_argument("results", type=Path)
parser.add_argument("--jobs", type=int, default=1)
args = parser.parse_args()

folder = args.data / EXTERNAL_COHORT
follow_up = read_table(folder / "incident_phecodes.csv")
events = follow_up.filter(regex="_event$").rename(columns=lambda name: name.removesuffix("_event"))
events = events.drop(columns=APNEA_PHECODES, errors="ignore")
frequent = events.sum().gt(MIN_CASES) & events.mean().gt(MIN_INCIDENCE)  # missing = not at risk
phecodes = list(events.columns[frequent])
participants = read_table(folder / "cohort.csv").merge(follow_up, on="record_id", validate="one_to_one")
scores = read_table(args.results / "scores" / f"{EXTERNAL_COHORT}.csv")

fitted = Parallel(n_jobs=args.jobs)(
    delayed(fit_axis)(*axis, participants, scores, phecodes) for axis in all_axes())
table = pd.DataFrame([row for rows in fitted for row in rows])
table = table.rename(columns={"beta": "log_hr", "ratio": "hr"})

# Benjamini-Hochberg correction over all axis-disease pairs with a stable model.
table["stable"] = table.p.notna() & ~table.fit_warning & table.n_events.gt(MIN_CASES)
table.loc[table.stable, "q"] = false_discovery_control(table.p[table.stable])
names = pd.read_csv(folder / "phecodes.csv", dtype={"phecode": str})
table = table.merge(names, on="phecode", how="left", validate="many_to_one")
table.sort_values(["q", "p"]).to_csv(args.results / "incident_disease.csv", index=False)
tested, significant = table[table.stable], table[table.q.lt(0.05)]
print(f"{len(tested)} tests of {tested.phecode.nunique()} phecodes; "
      f"{len(significant)} associations with {significant.phecode.nunique()} phecodes at q < 0.05")
