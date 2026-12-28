"""Consensus response axes: functional PCA across cohorts, and projection onto the axes."""

import numpy as np
import pandas as pd
from scipy.interpolate import BSpline
from scipy.optimize import linear_sum_assignment

from tmoss.design import (
    COMPONENTS, MAX_MISSING_FRACTION, MAX_MISSING_SECONDS, MIN_EVENTS, MIN_TIME_IN_BED, SAMPLING_RATE,
)


def longest_gap(missing):
    edges = np.flatnonzero(np.diff(np.r_[0, missing.astype(int), 0]))
    return max(edges[1::2] - edges[::2], default=0)


def eligible_curves(responses, cohort, signal):
    """Apply eligibility rules; return IDs, event counts, gap-filled curves and exclusion counts."""
    time_in_bed = responses.record_id.map(cohort.set_index("record_id").tib_min)
    curves = responses.drop(columns=["record_id", "n_events"]).to_numpy(dtype=float)
    missing = ~np.isfinite(curves)
    gap = np.array([longest_gap(row) for row in missing])
    complete = (missing.mean(axis=1) <= MAX_MISSING_FRACTION) & (
        gap <= MAX_MISSING_SECONDS * SAMPLING_RATE[signal])
    long_enough = time_in_bed.ge(MIN_TIME_IN_BED).to_numpy()
    enough_events = responses.n_events.ge(MIN_EVENTS).to_numpy()
    keep = long_enough & enough_events & complete
    exclusions = {
        "recordings": len(responses),
        "excluded_time_in_bed": int((~long_enough).sum()),
        "excluded_few_events": int((long_enough & ~enough_events).sum()),
        "excluded_missing_signal": int((long_enough & enough_events & ~complete).sum()),
        "included": int(keep.sum()),
    }
    index = np.arange(curves.shape[1])
    filled = np.array([np.interp(index, index[~gaps], row[~gaps])
                       for row, gaps in zip(curves[keep], missing[keep])]).reshape(-1, len(index))
    return responses.record_id[keep].to_numpy(), responses.n_events[keep].to_numpy(), filled, exclusions


def smoothing_matrix(time, smoothing_parameter):
    """Matrix S such that S @ curve is its penalized cubic B-spline fit.

    S = B (B'B + smoothing_parameter * P)^-1 B', where P holds the integrated
    products of the second derivatives of the basis functions.
    """
    n_basis = min(30, len(time) - 2)
    breaks = np.linspace(time[0], time[-1], n_basis - 2)
    knots = np.r_[[time[0]] * 3, breaks, [time[-1]] * 3]
    basis = BSpline.design_matrix(time, knots, 3).toarray()
    # Second derivatives are linear between breaks, so two Gauss points per interval are exact.
    half_width = np.diff(breaks) / 2
    center = breaks[:-1] + half_width
    points = np.r_[center - half_width / np.sqrt(3), center + half_width / np.sqrt(3)]
    curvature = BSpline(knots, np.eye(n_basis), 3).derivative(2)(points)
    penalty = (curvature * np.r_[half_width, half_width][:, None]).T @ curvature
    return basis @ np.linalg.solve(basis.T @ basis + smoothing_parameter * penalty, basis.T)


def smooth(curves, time, smoothing_parameter):
    return curves @ smoothing_matrix(time, smoothing_parameter).T


def select_smoothing(curves_by_cohort, time):
    """Minimize the generalized cross-validation error, weighting cohorts equally."""

    def error(log_parameter):
        matrix = smoothing_matrix(time, 10.0 ** log_parameter)
        leverage = np.diag(matrix)
        cohort_errors = [np.mean(((c - c @ matrix.T) / (1 - leverage)) ** 2) for c in curves_by_cohort]
        return np.mean(cohort_errors) / (1 - leverage.mean()) ** 2

    coarse = min(np.linspace(-4, 6, 11), key=error)
    low = coarse - (1.5 if coarse == -4 else 1)
    high = coarse + (1.5 if coarse == 6 else 1)
    return 10.0 ** min(np.linspace(low, high, 20), key=error)


def quadrature_weights(time):
    """Trapezoidal integration weights."""
    return np.convolve(np.diff(time), [0.5, 0.5])


def fit_axes(curves_by_cohort, time):
    """Functional PCA of the average of the cohort covariance functions (equal cohort weights)."""
    mean = np.mean([curves.mean(axis=0) for curves in curves_by_cohort], axis=0)
    covariance = np.mean([np.cov(curves, rowvar=False) for curves in curves_by_cohort], axis=0)
    root_weight = np.sqrt(quadrature_weights(time))
    eigenvalues, vectors = np.linalg.eigh(root_weight[:, None] * covariance * root_weight)
    largest = np.argsort(eigenvalues)[::-1][:len(COMPONENTS)]
    components = (vectors[:, largest] / root_weight[:, None]).T
    return mean, components, eigenvalues[largest] / eigenvalues.clip(0).sum()


def cosine_similarity(components, other, time):
    """Functional cosine similarity between two sets of axes."""
    return (components * quadrature_weights(time)) @ other.T


def match_axes(cosine):
    """Pair rows and columns one-to-one (Hungarian algorithm) by absolute cosine similarity."""
    return list(zip(*linear_sum_assignment(np.abs(cosine), maximize=True)))


def raw_scores(smoothed, mean, components, time):
    return (smoothed - mean) @ (components * quadrature_weights(time)).T


def score_scaling(scores):
    """1st/99th percentile limits, then mean and SD of the winsorized scores."""
    lower, upper = np.quantile(scores, [0.01, 0.99], axis=0)
    winsorized = np.clip(scores, lower, upper)
    return pd.DataFrame({"lower": lower, "upper": upper,
                         "mean": winsorized.mean(axis=0), "sd": winsorized.std(axis=0)}, index=COMPONENTS)


def standardize_scores(scores, scaling):
    winsorized = np.clip(scores, scaling.lower.to_numpy(), scaling.upper.to_numpy())
    return (winsorized - scaling["mean"].to_numpy()) / scaling.sd.to_numpy()


class ResponseAxes:
    """Response axes and score scaling read from a directory of two CSV tables."""

    def __init__(self, directory):
        axes = pd.read_csv(f"{directory}/axes.csv", float_precision="round_trip")
        scaling = pd.read_csv(f"{directory}/scaling.csv", float_precision="round_trip")
        self.axes = dict(tuple(axes.groupby(["signal", "background"])))
        self.scaling = dict(tuple(scaling.groupby(["signal", "background"])))

    def project(self, curves, signal, background):
        """Smooth, project and standardize curves; nothing is re-estimated from them."""
        axes = self.axes[signal, background]
        scaling = self.scaling[signal, background].set_index("component").loc[COMPONENTS]
        time = axes.time_s.to_numpy()
        smoothed = smooth(curves, time, scaling.smoothing_parameter.iloc[0])
        scores = raw_scores(smoothed, axes["mean"].to_numpy(), axes[COMPONENTS].to_numpy().T, time)
        return standardize_scores(scores, scaling)
