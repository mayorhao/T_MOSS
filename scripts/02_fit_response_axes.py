"""Step 2. Response axes across the four development cohorts and their reproducibility (Fig. 2a,b).

The published axes are in response_axes/, so this step is only needed to
reproduce how they were derived. Reproducibility is assessed by leave-one-cohort-out:
axes fitted in three cohorts are compared with axes fitted in the held-out cohort.

Reads   <data>/<cohort>/cohort.csv and <results>/responses/<cohort>/
Writes  <results>/response_axes/axes.csv, scaling.csv, reproducibility.csv

Run from the repository root:
    conda run -n tmoss python scripts/02_fit_response_axes.py data results --jobs 14
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tmoss.axes import (
    ResponseAxes, cosine_similarity, eligible_curves, fit_axes, match_axes, quadrature_weights, raw_scores,
    score_scaling, select_smoothing, smooth,
)
from tmoss.design import COMPONENTS, DEVELOPMENT_COHORTS, SCENARIOS, SEED
from tmoss.models import read_table
from tmoss.responses import time_axis

PUBLISHED_AXES = Path(__file__).resolve().parents[1] / "response_axes"


def final_axes(signal, background, curves, time):
    """Axes and score scaling estimated in all four cohorts."""
    smoothing_parameter = select_smoothing(list(curves.values()), time)
    smoothed = [smooth(c, time, smoothing_parameter) for c in curves.values()]
    mean, components, variance_explained = fit_axes(smoothed, time)

    # The sign of a principal component is arbitrary; use the published orientation.
    published = ResponseAxes(PUBLISHED_AXES).axes[signal, background][COMPONENTS].to_numpy().T
    components *= np.sign(np.sum(components * published, axis=1))[:, None]

    axes = pd.DataFrame({"signal": signal, "background": background, "time_s": time, "mean": mean,
                         **dict(zip(COMPONENTS, components))})
    scaling = score_scaling(np.vstack([raw_scores(s, mean, components, time) for s in smoothed]))
    scaling = scaling.rename_axis("component").reset_index()
    scaling.insert(0, "background", background)
    scaling.insert(0, "signal", signal)
    scaling["smoothing_parameter"] = smoothing_parameter
    scaling["variance_explained"] = variance_explained
    return axes, scaling


def leading_axes(coordinates):
    """First components of the average cohort covariance, in an orthonormal basis."""
    covariance = np.mean([np.cov(c, rowvar=False) for c in coordinates], axis=0)
    return np.linalg.eigh(covariance)[1][:, ::-1][:, :len(COMPONENTS)].T


def reproducibility(signal, background, held_out, curves, time, n_bootstraps):
    """Cosine similarity between axes of three cohorts and matched axes of the held-out cohort."""
    training = [cohort for cohort in DEVELOPMENT_COHORTS if cohort != held_out]
    parameter = select_smoothing([curves[cohort] for cohort in training], time)
    fold = {cohort: smooth(curves[cohort], time, parameter) for cohort in DEVELOPMENT_COHORTS}
    _, training_axes, _ = fit_axes([fold[cohort] for cohort in training], time)
    _, held_out_axes, variance = fit_axes([fold[held_out]], time)
    cosine = cosine_similarity(training_axes, held_out_axes, time)
    rows = pd.DataFrame([
        {"signal": signal, "background": background, "held_out_cohort": held_out,
         "training_component": COMPONENTS[i], "held_out_component": COMPONENTS[j],
         "abs_cosine": abs(cosine[i, j]), "held_out_variance_explained": variance[j]}
        for i, j in match_axes(cosine)])

    # Bootstrap participants within each cohort. Smoothed curves are combinations of at
    # most 30 spline functions, so their coordinates in that space hold all information.
    weighted = {cohort: values * np.sqrt(quadrature_weights(time)) for cohort, values in fold.items()}
    basis = np.linalg.svd(np.vstack(list(weighted.values())), full_matrices=False)[2][:30]
    coordinates = {cohort: values @ basis.T for cohort, values in weighted.items()}
    fold_number = [SCENARIOS.index((signal, background)), DEVELOPMENT_COHORTS.index(held_out)]
    rng = np.random.default_rng([SEED, *fold_number])
    similarity = np.empty((n_bootstraps, len(COMPONENTS)))
    for b in range(n_bootstraps):
        sample = {cohort: c[rng.integers(len(c), size=len(c))] for cohort, c in coordinates.items()}
        cosine = leading_axes([sample[c] for c in training]) @ leading_axes([sample[held_out]]).T
        for i, j in match_axes(cosine):
            similarity[b, i] = abs(cosine[i, j])
    rows["abs_cosine_bootstrap_mean"] = similarity.mean(axis=0)
    rows["ci_low"], rows["ci_high"] = np.quantile(similarity, [0.025, 0.975], axis=0)
    return rows


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("data", type=Path)
parser.add_argument("results", type=Path)
parser.add_argument("--jobs", type=int, default=1)
parser.add_argument("--bootstraps", type=int, default=2000)
args = parser.parse_args()

participants = {cohort: read_table(args.data / cohort / "cohort.csv") for cohort in DEVELOPMENT_COHORTS}
tasks, stability_tasks = [], []
for signal, background in SCENARIOS:
    curves = {}
    for cohort in DEVELOPMENT_COHORTS:
        responses = read_table(args.results / "responses" / cohort / f"{signal}_{background}.csv")
        curves[cohort] = eligible_curves(responses, participants[cohort], signal)[2]
    scenario = signal, background
    tasks.append(delayed(final_axes)(*scenario, curves, time_axis(signal)))
    stability_tasks += [delayed(reproducibility)(*scenario, cohort, curves, time_axis(signal), args.bootstraps)
                        for cohort in DEVELOPMENT_COHORTS]

axes, scaling = zip(*Parallel(n_jobs=args.jobs)(tasks))
stability = pd.concat(Parallel(n_jobs=args.jobs)(stability_tasks))
output = args.results / "response_axes"
output.mkdir(parents=True, exist_ok=True)
for name, table in {"axes": pd.concat(axes), "scaling": pd.concat(scaling), "reproducibility": stability}.items():
    table.to_csv(output / f"{name}.csv", index=False, float_format="%.17g")

folds = stability.groupby(["signal", "background", "held_out_cohort"]).held_out_variance_explained.sum()
similarity = stability.abs_cosine_bootstrap_mean
print(f"Median variance explained by three axes in held-out cohorts: {folds.median():.2%}")
print(f"Median cosine similarity over {len(stability)} comparisons: {similarity.median():.4f}; "
      f"{similarity.ge(0.9).sum()} at least 0.90")
