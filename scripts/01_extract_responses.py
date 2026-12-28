"""Step 1. Standardized responses around respiratory event termination, for one cohort.

Reads   <data>/<cohort>/events/<record_id>.csv and <data>/<cohort>/signals/<record_id>.h5
Writes  <results>/responses/<cohort>/<signal>_<background>.csv

Run from the repository root:
    conda run -n tmoss python scripts/01_extract_responses.py data results --cohort shhs --jobs 8
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tmoss.design import SCENARIOS
from tmoss.responses import recording_responses, time_axis

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("data", type=Path)
parser.add_argument("results", type=Path)
parser.add_argument("--cohort", required=True)
parser.add_argument("--jobs", type=int, default=1)
args = parser.parse_args()

event_files = sorted((args.data / args.cohort / "events").glob("*.csv"))
signal_files = [args.data / args.cohort / "signals" / f"{path.stem}.h5" for path in event_files]
recordings = Parallel(n_jobs=args.jobs)(
    delayed(recording_responses)(events, signals) for events, signals in zip(event_files, signal_files))

output = args.results / "responses" / args.cohort
output.mkdir(parents=True, exist_ok=True)
for signal, background in SCENARIOS:
    rows = [
        [path.stem, responses[signal, background][0], *responses[signal, background][1]]
        for path, responses in zip(event_files, recordings) if (signal, background) in responses
    ]
    table = pd.DataFrame(rows, columns=["record_id", "n_events", *time_axis(signal)])
    table.to_csv(output / f"{signal}_{background}.csv", index=False)
    print(f"{args.cohort} {signal} {background}: {len(table)} of {len(event_files)} recordings with events")
