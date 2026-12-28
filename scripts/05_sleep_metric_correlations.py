"""Step 5. Correlation of the response axes with age, BMI and conventional sleep metrics (Fig. 3).

Spearman correlations within each development cohort are Fisher z-transformed,
pooled by random-effects meta-analysis (DerSimonian-Laird) and transformed back.

Reads   <data>/<cohort>/cohort.csv and <results>/scores/<cohort>.csv
Writes  <results>/sleep_metric_correlations.csv

Run from the repository root:
    conda run -n tmoss python scripts/05_sleep_metric_correlations.py data results
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, norm, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tmoss.design import DEVELOPMENT_COHORTS
from tmoss.models import all_axes, read_table, scenario_data

METRICS = ["age", "bmi", "ahi", "t90_pct", "hypoxic_burden", "arousal_index",
           "tst_min", "sleep_efficiency_pct", "nrem_pct", "rem_pct"]


def pool_correlations(rho, n):
    """DerSimonian-Laird random-effects estimate on the Fisher z scale."""
    z, weight = np.arctanh(rho), n - 3
    q = np.sum(weight * (z - np.average(z, weights=weight)) ** 2)
    tau2 = max(0, (q - (len(z) - 1)) / (weight.sum() - np.sum(weight ** 2) / weight.sum()))
    weight = 1 / (1 / weight + tau2)
    mean, se = np.average(z, weights=weight), 1 / np.sqrt(weight.sum())
    return {"rho": np.tanh(mean), "ci_low": np.tanh(mean - 1.96 * se), "ci_high": np.tanh(mean + 1.96 * se),
            "p": 2 * norm.sf(abs(mean / se))}


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("data", type=Path)
parser.add_argument("results", type=Path)
args = parser.parse_args()

participants = {cohort: read_table(args.data / cohort / "cohort.csv") for cohort in DEVELOPMENT_COHORTS}
scores = {cohort: read_table(args.results / "scores" / f"{cohort}.csv") for cohort in DEVELOPMENT_COHORTS}
rows = []
for signal, background, component in all_axes():
    data = [scenario_data(participants[cohort], scores[cohort], signal, background)
            for cohort in DEVELOPMENT_COHORTS]
    for metric in METRICS:
        pairs = [table[[component, metric]].dropna() for table in data]
        rho = np.array([spearmanr(pair[component], pair[metric]).statistic for pair in pairs])
        n = np.array([len(pair) for pair in pairs])
        rows.append({"signal": signal, "background": background, "component": component, "metric": metric,
                     "n": n.sum(), **pool_correlations(rho, n)})
table = pd.DataFrame(rows)
table["q"] = false_discovery_control(table.p)
table.to_csv(args.results / "sleep_metric_correlations.csv", index=False)
print(table.assign(rho=table.rho.abs()).groupby("metric", sort=False).rho.median().round(3).to_string())
