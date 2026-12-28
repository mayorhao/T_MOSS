"""Regression models for the association of response axes with outcomes."""

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from lifelines import CoxPHFitter
from lifelines.exceptions import ConvergenceError

from tmoss.design import COMPONENTS, DEMOGRAPHICS, MIN_CASES, SCENARIOS

ESTIMATES = ["beta", "se", "ratio", "ci_low", "ci_high", "p"]


def all_axes():
    """The 42 response axes as (signal, background, component)."""
    return [(signal, background, component) for signal, background in SCENARIOS for component in COMPONENTS]


def read_table(path):
    return pd.read_csv(path, dtype={"record_id": str})


def scenario_data(cohort, scores, signal, background):
    """Covariates and outcomes joined to the scores of one signal and background."""
    selected = scores[scores.signal.eq(signal) & scores.background.eq(background)]
    return cohort.merge(selected[["record_id", *COMPONENTS]], on="record_id", validate="one_to_one")


def standardize(values):
    """Winsorize at the 1st and 99th percentiles, then scale to mean 0 and SD 1."""
    values = values.clip(*np.nanquantile(values, [0.01, 0.99]))
    return (values - values.mean()) / values.std(ddof=0)


def design_matrix(data, axes, covariates):
    """Axes and covariates, with sex and race as indicators; constant terms are dropped."""
    design = pd.get_dummies(data[[*axes, *covariates]], columns=["sex", "race"], drop_first=True, dtype=float)
    return design.loc[:, design.nunique() > 1]


def cox_design(data, time, event, axes, covariates):
    """Participants with valid follow-up and complete covariates, ready for a Cox model.

    Sleep metrics are standardized. Competing events (code 2) are censored.
    """
    data = data[data[time].gt(0) & data[event].isin([0, 1, 2])].dropna(subset=DEMOGRAPHICS)
    for metric in set(covariates) - set(DEMOGRAPHICS):
        data = data.assign(**{metric: standardize(data[metric])})
    data = data.dropna(subset=[*axes, *covariates])
    return design_matrix(data, axes, covariates).assign(time=data[time], event=data[event].eq(1).astype(int))


def run_cox(design):
    """Cox model with robust standard errors; return its coefficient table and a warning flag."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            fit = CoxPHFitter().fit(design, "time", "event", robust=True)
        except ConvergenceError:
            return None, True
    # lifelines warns about non-convergence and (near-)complete separation.
    messages = " ".join(str(item.message) for item in caught).lower()
    return fit.summary, any(
        word in messages for word in ("converg", "separation", "non-unique", "suspiciously close"))


def fit_cox(data, time, event, axis, covariates):
    """Hazard ratio per 1-SD higher score of one axis."""
    design = cox_design(data, time, event, [axis], covariates)
    result = {"n": len(design), "n_events": int(design.event.sum()), "fit_warning": False,
              **dict.fromkeys(ESTIMATES, np.nan)}
    if result["n_events"] == 0:
        return result
    summary, result["fit_warning"] = run_cox(design)
    if summary is not None:
        columns = ["coef", "se(coef)", "exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]
        result.update(zip(ESTIMATES, summary.loc[axis, columns]))
    return result


def fit_cox_pair(design, first, second):
    """Coefficients of two terms of one Cox model with their robust variances and covariance."""
    summary, _ = run_cox(design)
    beta, variance = summary["coef"], summary["se(coef)"] ** 2
    # Replacing the second term by its difference from the first turns the first
    # coefficient into the sum of both, whose variance contains the covariance.
    shifted, _ = run_cox(design.assign(**{second: design[second] - design[first]}))
    variance_of_sum = shifted["se(coef)"][first] ** 2
    return {"n": len(design), "n_events": int(design.event.sum()),
            "beta_1": beta[first], "beta_2": beta[second], "var_1": variance[first], "var_2": variance[second],
            "cov": (variance_of_sum - variance[first] - variance[second]) / 2}


def fit_logistic(data, outcome, axis, covariates):
    """Odds ratio per 1-SD higher score of one axis; fitted only when there are enough cases."""
    data = data[data[outcome].notna()]
    n_cases = int(data[outcome].sum())
    result = {"n": len(data), "n_cases": n_cases, "converged": False, **dict.fromkeys(ESTIMATES, np.nan)}
    if n_cases <= MIN_CASES:
        return result
    design = sm.add_constant(design_matrix(data, [axis], covariates))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sm.GLM(data[outcome].astype(float), design, family=sm.families.Binomial()).fit(maxiter=100)
    beta, se, p = fit.params[axis], fit.bse[axis], fit.pvalues[axis]
    result.update(zip(ESTIMATES, [beta, se, np.exp(beta), np.exp(beta - 1.96 * se), np.exp(beta + 1.96 * se), p]))
    result["converged"] = bool(fit.converged and np.isfinite([beta, se, p]).all())
    return result
