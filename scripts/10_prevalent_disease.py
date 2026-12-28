"""Step 10. Phenome-wide association of the response axes with prevalent disease in MGH (Fig. 5).

Reads   <data>/mgh/cohort.csv, prevalent_phecodes.csv, phecodes.csv and <results>/scores/mgh.csv
Writes  <results>/prevalent_disease.csv

Run from the repository root:
    conda run -n tmoss python scripts/10_prevalent_disease.py data results --jobs 16
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import false_discovery_control

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tmoss.design import APNEA_PHECODES, DEMOGRAPHICS, EXTERNAL_COHORT, full_adjustment
from tmoss.models import all_axes, fit_logistic, read_table, scenario_data, standardize


def fit_axis(signal, background, component, participants, scores, phecodes):
    covariates = full_adjustment(background)
    data = scenario_data(participants, scores, signal, background).dropna(subset=covariates)
    for metric in set(covariates) - set(DEMOGRAPHICS):
        data[metric] = standardize(data[metric])
    return [
        {"signal": signal, "background": background, "component": component,
         "phecode": phecode, **fit_logistic(data, phecode, component, covariates)}
        for phecode in phecodes
    ]


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("data", type=Path)
parser.add_argument("results", type=Path)
parser.add_argument("--jobs", type=int, default=1)
args = parser.parse_args()

folder = args.data / EXTERNAL_COHORT
diagnoses = read_table(folder / "prevalent_phecodes.csv").drop(columns=APNEA_PHECODES, errors="ignore")
phecodes = [column for column in diagnoses if column != "record_id"]
participants = read_table(folder / "cohort.csv").merge(diagnoses, on="record_id", validate="one_to_one")
scores = read_table(args.results / "scores" / f"{EXTERNAL_COHORT}.csv")

fitted = Parallel(n_jobs=args.jobs)(
    delayed(fit_axis)(*axis, participants, scores, phecodes) for axis in all_axes())
table = pd.DataFrame([row for rows in fitted for row in rows])
table = table.rename(columns={"beta": "log_or", "ratio": "or"})

# Benjamini-Hochberg correction over all axis-diagnosis pairs.
table.loc[table.converged, "q"] = false_discovery_control(table.p[table.converged])
names = pd.read_csv(folder / "phecodes.csv", dtype={"phecode": str})
table = table.merge(names, on="phecode", how="left", validate="many_to_one")
table.sort_values(["q", "p"]).to_csv(args.results / "prevalent_disease.csv", index=False)
tested, significant = table[table.converged], table[table.q.lt(0.05)]
print(f"{len(tested)} tests of {tested.phecode.nunique()} phecodes; "
      f"{len(significant)} associations with {significant.phecode.nunique()} phecodes at q < 0.05")
