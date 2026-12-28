"""Event-locked responses, standardized against reference windows from the same sleep background."""

import warnings

import h5py
import numpy as np
import pandas as pd

from tmoss.design import (
    BACKGROUND_STAGES, N_REFERENCES, SAMPLING_RATE, SCENARIOS, SEED, WINDOW_END, WINDOW_START,
)

STAGES = ["wake", "N1", "N2", "N3", "REM", "unscored"]
STAGE_PROBABILITY_COLUMN = {"stage_prob_WAKE": 0, "stage_prob_N3": 3, "stage_prob_REM": 4}


def time_axis(signal):
    fs = SAMPLING_RATE[signal]
    return WINDOW_START + np.arange((WINDOW_END - WINDOW_START) * fs) / fs


def stage_at(stages, times):
    """Sleep stage at each time; empty where the recording is not staged."""
    index = np.searchsorted(stages.start_s, times, side="right") - 1
    staged = (index >= 0) & (times < stages.end_s.to_numpy()[index])
    return np.where(staged, stages.event.to_numpy()[index], "")


def dominant_stage(stages, start, end):
    """Stage covering most of [start, end); ties go to the earlier stage.

    With 30-s epochs, this stage always covers at least half of the 35-s window.
    """
    overlap = np.minimum(stages.end_s, end) - np.maximum(stages.start_s, start)
    overlap = overlap[overlap > 0].groupby(stages.event, sort=False).sum()
    return overlap.idxmax() if len(overlap) else ""


def read_events(path):
    """Read one annotation table and return stages, respiratory event ends, arousals and spindles."""
    events = pd.read_csv(path).sort_values("start_s", kind="stable")
    duration = (events.end_s - events.start_s).round(6)
    stages = events[events.event.isin(STAGES)].reset_index(drop=True)
    arousals = events[events.event.eq("arousal") & duration.ge(3)]
    spindles = events[events.event.eq("spindle") & duration.gt(0)]

    # Respiratory events last at least 10 s and end during scored sleep.
    respiratory_end = events.end_s[events.event.eq("respiratory") & duration.ge(10)].to_numpy()
    if stages.empty:
        return stages, respiratory_end, arousals, spindles
    stage_at_end = stage_at(stages, respiratory_end)
    respiratory_end = respiratory_end[~np.isin(stage_at_end, ["wake", "unscored"])]
    return stages, respiratory_end, arousals, spindles


def reference_times(stages, background, n_events):
    """Times of the reference windows, shaped (repetitions, events).

    Reference windows are placed at random, independently of respiratory events.
    Each complete window lies inside one uninterrupted stretch of the background.
    """
    rows = stages[stages.event.isin(BACKGROUND_STAGES[background])]
    start, end = rows.start_s.to_numpy(), rows.end_s.to_numpy()
    interrupted = start[1:] > end[:-1] + 1e-9
    first = start[np.r_[True, interrupted]] - WINDOW_START
    last = end[np.r_[interrupted, True]] - WINDOW_END
    first, length = first[last > first], (last - first)[last > first]
    if len(first) == 0:
        return np.full((N_REFERENCES, n_events), np.nan)
    rng = np.random.default_rng([SEED, {"REM": 1, "NREM": 2}[background]])
    stretch = rng.choice(len(first), size=(N_REFERENCES, n_events), p=length / length.sum())
    return first[stretch] + rng.random(stretch.shape) * length[stretch]


def binary_sampler(intervals):
    """Return a function giving 1 where a 1-s bin overlaps any interval, otherwise 0."""
    intervals = intervals.sort_values("start_s")
    start = np.r_[-np.inf, intervals.start_s]
    latest_end = np.maximum.accumulate(np.r_[-np.inf, intervals.end_s])

    def sample(bin_start):
        index = np.searchsorted(start, bin_start + 1, side="left") - 1
        return (latest_end[index] > bin_start).astype(float)

    return sample


def continuous_sampler(time, values):
    """Return a linear interpolator that keeps missing samples missing."""
    return lambda query: np.interp(query, time, values, left=np.nan, right=np.nan)


def signal_samplers(signals_path, arousals, spindles):
    """One sampler per signal available for this recording."""
    samplers = {"arousal": binary_sampler(arousals), "spindle": binary_sampler(spindles)}
    with h5py.File(signals_path) as h5:
        for signal, name in (("hr", "hr"), ("rmssd_10s", "rmssd")):
            if name in h5:
                time = np.asarray(h5[f"{name}_time_s"], dtype=float).ravel()
                samplers[signal] = continuous_sampler(time, np.asarray(h5[name], dtype=float).ravel())
        if "spo2" in h5:
            spo2 = np.asarray(h5["spo2"], dtype=float).ravel()
            samplers["spo2"] = continuous_sampler(np.arange(len(spo2)), spo2)
        if "stage_probability" in h5:
            probability = np.asarray(h5["stage_probability"], dtype=float)
            time = np.arange(len(probability)) / 2 + 0.25
            for signal, column in STAGE_PROBABILITY_COLUMN.items():
                samplers[signal] = continuous_sampler(time, probability[:, column])
    return samplers


def normalized_response(sample, event_times, references, relative_time):
    """Z(t) = (X(t) - b(t)) / s(t).

    X is the mean response over events; b and s are the mean and SD of the
    2,000 averages over reference windows.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # time points without data stay missing
        observed = np.nanmean(sample(event_times[:, None] + relative_time), axis=0)
        null = np.array([np.nanmean(sample(times[:, None] + relative_time), axis=0) for times in references])
        null_mean, null_sd = np.nanmean(null, axis=0), np.nanstd(null, axis=0, ddof=1)
    null_sd = np.where(null_sd > 1e-6, null_sd, np.nan)
    return (observed - null_mean) / null_sd


def recording_responses(events_path, signals_path):
    """Return {(signal, background): (number of events, Z(t))} for one recording."""
    stages, event_times, arousals, spindles = read_events(events_path)
    if stages.empty or len(event_times) == 0:
        return {}
    samplers = signal_samplers(signals_path, arousals, spindles)
    event_stage = np.array([
        dominant_stage(stages, t + WINDOW_START, t + WINDOW_END) for t in event_times
    ])
    responses = {}
    for background, background_stages in BACKGROUND_STAGES.items():
        times = event_times[np.isin(event_stage, background_stages)]
        if len(times) == 0:
            continue
        references = reference_times(stages, background, len(times))
        for signal, sample in samplers.items():
            if (signal, background) in SCENARIOS:
                z = normalized_response(sample, times, references, time_axis(signal))
                responses[signal, background] = len(times), z
    return responses
