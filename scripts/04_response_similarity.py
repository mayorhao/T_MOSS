"""Step 4. Similarity between the responses of the same participants (Fig. 2c,d).

Reads   <data>/<cohort>/cohort.csv and <results>/responses/<cohort>/
Writes  <results>/response_similarity.csv           median cosine similarity per cohort and response pair
        <results>/response_similarity_agreement.csv  agreement of these medians between cohorts

Run from the repository root:
    conda run -n tmoss python scripts/04_response_similarity.py data results
"""

import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tmoss.axes import ResponseAxes, eligible_curves, quadrature_weights, smooth
from tmoss.design import BACKGROUND_STAGES, DEVELOPMENT_COHORTS, SAMPLING_RATE, SCENARIOS
from tmoss.models import read_table
from tmoss.responses import time_axis

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("data", type=Path)
parser.add_argument("results", type=Path)
args = parser.parse_args()

scaling = ResponseAxes(Path(__file__).resolve().parents[1] / "response_axes").scaling
weights = quadrature_weights(time_axis("arousal"))  # all responses are compared at 1-s steps
rows = []
for cohort in DEVELOPMENT_COHORTS:
    participants = read_table(args.data / cohort / "cohort.csv")
    curves = {}
    for signal, background in SCENARIOS:
        responses = read_table(args.results / "responses" / cohort / f"{signal}_{background}.csv")
        record_ids, _, values, _ = eligible_curves(responses, participants, signal)
        smoothing_parameter = scaling[signal, background].smoothing_parameter.iloc[0]
        smoothed = smooth(values, time_axis(signal), smoothing_parameter)[:, ::SAMPLING_RATE[signal]]
        length = np.sqrt((smoothed ** 2 * weights).sum(axis=1, keepdims=True))
        curves[signal, background] = pd.DataFrame(smoothed / length, index=record_ids)
    for background in BACKGROUND_STAGES:
        signals = [signal for signal, b in SCENARIOS if b == background]
        for first, second in combinations(signals, 2):
            a, b = curves[first, background].align(curves[second, background], join="inner", axis=0)
            cosine = (a.to_numpy() * b.to_numpy() * weights).sum(axis=1)
            rows.append({"cohort": cohort, "background": background, "response_1": first, "response_2": second,
                         "n": len(cosine), "median_cosine": np.median(cosine)})
similarity = pd.DataFrame(rows)
similarity.to_csv(args.results / "response_similarity.csv", index=False)

agreement = []
for background, table in similarity.groupby("background"):
    medians = table.pivot(index=["response_1", "response_2"], columns="cohort", values="median_cosine")
    for first, second in combinations(DEVELOPMENT_COHORTS, 2):
        agreement.append({"background": background, "cohort_1": first, "cohort_2": second,
                          "pearson": medians[first].corr(medians[second]),
                          "spearman": medians[first].corr(medians[second], method="spearman")})
agreement = pd.DataFrame(agreement)
agreement.to_csv(args.results / "response_similarity_agreement.csv", index=False)
print(agreement.groupby("background").pearson.agg(["min", "max"]).round(3).to_string())
