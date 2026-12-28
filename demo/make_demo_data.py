"""Create small synthetic inputs that exercise every analysis step.

- demo/data/example: two synthetic recordings (events and signals) for step 1
- demo/data/<cohort>: covariates and outcomes of five synthetic cohorts
- demo/results/responses/<cohort>: synthetic response curves for these cohorts,
  built from the published axes plus noise, in the format written by step 1

In the synthetic cohorts, a higher NREM arousal PC1 raises the risk of death and
disease. All values are simulated and carry no information about the study.

Run from the repository root:
    conda run -n tmoss python demo/make_demo_data.py
"""

import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tmoss.axes import ResponseAxes
from tmoss.design import COMPONENTS, SCENARIOS

DATA, RESULTS = ROOT / "demo/data", ROOT / "demo/results"
PARTICIPANTS = {"shhs": 200, "mros": 200, "mesa": 200, "sof": 200, "mgh": 400}
PHECODES = {"401.1": ("Hypothetical disease A", "circulatory system"),
            "250.2": ("Hypothetical disease B", "endocrine/metabolic"),
            "296.2": ("Hypothetical disease C", "mental disorders")}
rng = np.random.default_rng(0)


def make_recording(record_id, hours=6):
    """First half NREM, second half REM, with 15 respiratory events in each."""
    seconds = hours * 3600
    ends = np.r_[np.linspace(300, seconds / 2 - 300, 15), np.linspace(seconds / 2 + 300, seconds - 300, 15)].round(1)
    arousals = np.r_[ends + 1, rng.uniform(10, seconds - 20, 400).round(1)]
    spindles = rng.uniform(10, seconds - 20, 700).round(1)
    events = pd.concat([
        pd.DataFrame({"event": ["N2", "REM"], "start_s": [0, seconds / 2], "end_s": [seconds / 2, seconds]}),
        pd.DataFrame({"event": "respiratory", "start_s": ends - 15, "end_s": ends}),
        pd.DataFrame({"event": "arousal", "start_s": arousals, "end_s": arousals + 5}),
        pd.DataFrame({"event": "spindle", "start_s": spindles, "end_s": spindles + 1}),
    ])

    def after_events(time, delay, width):
        return sum(np.exp(-(((time - end - delay) / width) ** 2)) for end in ends)

    fast, slow, half = np.arange(seconds * 10) / 10, np.arange(seconds), np.arange(seconds * 2) / 2 + 0.25
    probability = np.stack([1.5 + np.sin(half / 23 + stage) for stage in range(5)], axis=1)
    signals = {
        "hr": 65 + 3 * np.sin(fast / 17) + 7 * after_events(fast, 6, 5), "hr_time_s": fast,
        "rmssd": 35 + 4 * np.sin(slow / 19) + 4 * after_events(slow, 8, 6), "rmssd_time_s": slow,
        "spo2": 96 + np.sin(slow / 37) - 3 * after_events(slow, 3, 7),
        "stage_probability": probability / probability.sum(axis=1, keepdims=True),
    }
    for folder in ("events", "signals"):
        (DATA / "example" / folder).mkdir(parents=True, exist_ok=True)
    events.sort_values("start_s").to_csv(DATA / f"example/events/{record_id}.csv", index=False)
    with h5py.File(DATA / f"example/signals/{record_id}.h5", "w") as h5:
        for name, values in signals.items():
            h5[name] = values


def make_cohort(cohort, n, axes):
    ids = [f"{cohort}{i:04d}" for i in range(n)]
    (DATA / cohort).mkdir(parents=True, exist_ok=True)
    (RESULTS / "responses" / cohort).mkdir(parents=True, exist_ok=True)

    # Response curves = published mean + random component scores x components + noise.
    for signal, background in SCENARIOS:
        curves = axes.axes[signal, background]
        spread = axes.scaling[signal, background].set_index("component").sd[COMPONENTS].to_numpy()
        z = rng.normal(size=(n, len(COMPONENTS)))
        if (signal, background) == ("arousal", "NREM"):
            risk = z[:, 0]
        noise = rng.normal(scale=0.2, size=(n, len(curves)))
        responses = curves["mean"].to_numpy() + (z * spread) @ curves[COMPONENTS].to_numpy().T + noise
        table = pd.DataFrame(responses, columns=curves.time_s)
        table.insert(0, "n_events", rng.integers(5, 80, n))
        table.insert(0, "record_id", ids)
        table.to_csv(RESULTS / f"responses/{cohort}/{signal}_{background}.csv", index=False, float_format="%.4f")

    def follow_up(rate):
        """Event indicator and time in days, with random censoring."""
        event_time, censoring = rng.exponential(4000 / rate / np.exp(0.6 * risk)), rng.uniform(1500, 4000, n)
        return (event_time < censoring).astype(int), np.minimum(event_time, censoring).round(1)

    nrem = rng.uniform(65, 90, n)
    table = pd.DataFrame({
        "record_id": ids, "tib_min": rng.uniform(280, 540, n), "age": rng.uniform(45, 85, n),
        "bmi": rng.uniform(20, 38, n), "sex": {"mros": 1, "sof": 2}.get(cohort, rng.integers(1, 3, n)),
        "race": rng.integers(1, 3, n), "ahi": rng.gamma(2, 8, n), "tst_min": rng.uniform(240, 450, n),
        "t90_pct": rng.exponential(5, n), "arousal_index": rng.uniform(5, 45, n),
        "hypoxic_burden": rng.exponential(40, n), "sleep_efficiency_pct": rng.uniform(60, 95, n),
        "nrem_pct": nrem, "rem_pct": 100 - nrem,
    })
    table["death"], table["death_time"] = follow_up(rate=1)
    if cohort != "mgh":
        table["cvd_death"], table["cvd_death_time"] = table.death * rng.integers(0, 2, n), table.death_time
    table.round(3).to_csv(DATA / cohort / "cohort.csv", index=False)

    if cohort == "mgh":
        prevalent, incident = pd.DataFrame({"record_id": ids}), pd.DataFrame({"record_id": ids})
        for phecode in PHECODES:
            prevalent[phecode] = rng.binomial(1, 1 / (1 + np.exp(1 - 0.6 * risk)))
            incident[f"{phecode}_event"], incident[f"{phecode}_time"] = follow_up(rate=0.8)
        prevalent.to_csv(DATA / "mgh/prevalent_phecodes.csv", index=False)
        incident.to_csv(DATA / "mgh/incident_phecodes.csv", index=False)
        names = [(phecode, *description) for phecode, description in PHECODES.items()]
        pd.DataFrame(names, columns=["phecode", "name", "category"]).to_csv(DATA / "mgh/phecodes.csv", index=False)


for record_id in ("example01", "example02"):
    make_recording(record_id)
published_axes = ResponseAxes(ROOT / "response_axes")
for name, size in PARTICIPANTS.items():
    make_cohort(name, size, published_axes)
print(f"Synthetic inputs written to {DATA} and {RESULTS / 'responses'}")
