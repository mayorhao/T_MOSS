"""Check that the demo recovered the associations built into the synthetic data.

Run from the repository root, after demo/run_demo.sh has finished all steps:
    conda run -n tmoss python demo/check_demo.py
"""

from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results"


def driver(table):
    """Rows of the axis that drives the simulated outcomes."""
    return table[table.signal.eq("arousal") & table.background.eq("NREM") & table.component.eq("PC1")]


def read(name):
    return pd.read_csv(RESULTS / f"{name}.csv", dtype={"phecode": str})


example = read("responses/example/arousal_NREM")
assert example.n_events.tolist() == [15, 15]
assert example["2.0"].gt(2).all(), "arousals follow the synthetic respiratory events"

reproducibility = read("response_axes/reproducibility")
assert len(reproducibility) == 168 and reproducibility.abs_cosine.median() > 0.9
assert len(read("response_similarity")) == 4 * (28 + 15)
assert len(read("sleep_metric_correlations")) == 42 * 10

mortality = read("mortality_meta")
assert mortality.groupby(["outcome", "adjustment"]).size().tolist() == [42] * 4
assert driver(mortality).query("outcome == 'all_cause'").q.lt(0.05).all()
assert [len(read(f"mortality_{name}")) for name in ("nonlinearity", "sex", "background")] == [42, 42, 16]
assert driver(read("mortality_replication")).replicated.all()
assert driver(read("prevalent_disease")).q.lt(0.05).all()
assert driver(read("incident_disease")).q.lt(0.05).all()
assert driver(read("incremental_prediction")).delta_uno_c.gt(0).all()
print("Demo passed: all steps ran and the simulated associations were recovered")
