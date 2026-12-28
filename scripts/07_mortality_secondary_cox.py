"""Step 7. Secondary analyses of all-cause mortality within each development cohort.

- Nonlinearity: restricted cubic spline of the score with three knots (Extended Data Fig. 4)
- Sex: interaction of the score with male sex, in the cohorts that include both sexes
- Sleep background: matched NREM and REM axes of the same signal in one joint model

All models use the full adjustment.

Reads   <data>/<cohort>/cohort.csv and <results>/scores/<cohort>.csv
Writes  <results>/mortality_spline_cox.csv, mortality_sex_cox.csv, mortality_background_cox.csv

Run from the repository root:
    conda run -n tmoss python scripts/07_mortality_secondary_cox.py data results --jobs 8
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tmoss.axes import ResponseAxes, cosine_similarity, match_axes
from tmoss.design import COMPONENTS, DEVELOPMENT_COHORTS, SAMPLING_RATE, SCENARIOS, full_adjustment
from tmoss.models import all_axes, cox_design, fit_cox_pair, read_table, scenario_data

MIN_SIMILARITY = 0.8  # smallest absolute cosine similarity of matched NREM and REM axes


def spline_term(x, knots):
    """Nonlinear term of a restricted cubic spline with three knots."""
    first, middle, last = [np.maximum(x - knot, 0) ** 3 for knot in knots]
    return (first - last) / (knots[2] - knots[0]) - (middle - last) / (knots[2] - knots[1])


def fit_spline(axis, participants, scores):
    """Linear and nonlinear coefficients per cohort, with knots shared by all cohorts."""
    signal, background, component = axis
    designs = {}
    for cohort in DEVELOPMENT_COHORTS:
        data = scenario_data(participants[cohort], scores[cohort], signal, background)
        designs[cohort] = cox_design(data, "death_time", "death", [component], full_adjustment(background))
    knots = np.quantile(np.concatenate([d[component] for d in designs.values()]), [0.1, 0.5, 0.9])
    return [
        {"signal": signal, "background": background, "component": component, "cohort": cohort,
         **dict(zip(["knot_1", "knot_2", "knot_3"], knots)),
         **fit_cox_pair(design.assign(nonlinear=spline_term(design[component], knots)), component, "nonlinear")}
        for cohort, design in designs.items()
    ]


def fit_sex_interaction(axis, participants, scores):
    """Log hazard ratio in women (beta_1) and its difference in men (beta_2)."""
    signal, background, component = axis
    rows = []
    for cohort in ("shhs", "mesa"):
        data = scenario_data(participants[cohort], scores[cohort], signal, background)
        data["PC_male"] = data[component] * data.sex.eq(1)
        design = cox_design(data, "death_time", "death", [component, "PC_male"], full_adjustment(background))
        rows.append({"signal": signal, "background": background, "component": component, "cohort": cohort,
                     **fit_cox_pair(design, component, "PC_male")})
    return rows


def matched_backgrounds():
    """NREM and REM axes of the same signal with similar shape."""
    axes = ResponseAxes(Path(__file__).resolve().parents[1] / "response_axes").axes
    for signal in SAMPLING_RATE:
        if (signal, "REM") not in SCENARIOS:
            continue
        nrem, rem = axes[signal, "NREM"], axes[signal, "REM"]
        cosine = cosine_similarity(nrem[COMPONENTS].to_numpy().T, rem[COMPONENTS].to_numpy().T,
                                   nrem.time_s.to_numpy())
        for i, j in match_axes(cosine):
            if abs(cosine[i, j]) >= MIN_SIMILARITY:
                yield signal, COMPONENTS[i], COMPONENTS[j], cosine[i, j]


def fit_backgrounds(match, participants, scores):
    """Log hazard ratios of matched NREM (beta_1) and REM (beta_2) axes, adjusted for each other.

    The REM score is reversed where needed, so that both axes describe the same shape.
    """
    signal, nrem_component, rem_component, cosine = match
    rows = []
    for cohort in DEVELOPMENT_COHORTS:
        data = scenario_data(participants[cohort], scores[cohort], signal, "NREM")
        rem = scores[cohort][scores[cohort].signal.eq(signal) & scores[cohort].background.eq("REM")]
        data = data.assign(nrem=data[nrem_component])[[*participants[cohort], "nrem"]].merge(
            rem[["record_id", rem_component]].rename(columns={rem_component: "rem"}), on="record_id")
        data["rem"] *= np.sign(cosine)
        design = cox_design(data, "death_time", "death", ["nrem", "rem"], full_adjustment("NREM"))
        rows.append({"signal": signal, "nrem_component": nrem_component, "rem_component": rem_component,
                     "cosine": cosine, "cohort": cohort, **fit_cox_pair(design, "nrem", "rem")})
    return rows


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("data", type=Path)
parser.add_argument("results", type=Path)
parser.add_argument("--jobs", type=int, default=1)
args = parser.parse_args()

participants = {cohort: read_table(args.data / cohort / "cohort.csv") for cohort in DEVELOPMENT_COHORTS}
scores = {cohort: read_table(args.results / "scores" / f"{cohort}.csv") for cohort in DEVELOPMENT_COHORTS}
for name, fit, items in [
    ("spline", fit_spline, all_axes()),
    ("sex", fit_sex_interaction, all_axes()),
    ("background", fit_backgrounds, list(matched_backgrounds())),
]:
    fitted = Parallel(n_jobs=args.jobs)(delayed(fit)(item, participants, scores) for item in items)
    table = pd.DataFrame([row for rows in fitted for row in rows])
    table.to_csv(args.results / f"mortality_{name}_cox.csv", index=False)
    print(f"{name}: {len(items)} axes or axis pairs, {len(table)} cohort-specific models")
