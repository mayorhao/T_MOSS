"""Heart rate (10 Hz) and RMSSD (1 Hz) from the ECG of one polysomnogram.

Adapted from the ECG feature extraction of CAISR (https://github.com/bdsp-core/CAISR-App);
see LICENSE in this directory.

Writes the datasets hr, hr_time_s, rmssd and rmssd_time_s used by scripts/01_extract_responses.py.

Run from the repository root:
    conda run -n tmoss python ecg/extract_hr_rmssd.py recording.edf data/shhs/signals/recording.h5
"""

import argparse
from pathlib import Path

import h5py
import mne
import neurokit2 as nk
import numpy as np
from scipy.signal import resample_poly

ECG_CHANNELS = ["ecg", "ekg", "ecg-la", "ecg-v1", "ecg l", "ecgl", "ecg ii", "ecg l-ecg r", "ecg1"]


def read_ecg(path, channel=None):
    """Read the ECG channel at its original sampling rate."""
    recording = mne.io.read_raw_edf(path, preload=False, verbose="error")
    names = {" ".join(name.lower().split()): name for name in recording.ch_names}
    if channel is None:
        matches = [names[name] for name in ECG_CHANNELS if name in names]
        matches += [original for name, original in names.items() if "ecg" in name or "ekg" in name]
        if not matches:
            raise ValueError(f"No ECG channel found; choose --channel from {recording.ch_names}")
        channel = matches[0]
    return recording.get_data(picks=[channel])[0], round(recording.info["sfreq"])


def heart_rate_and_peaks(ecg, fs):
    """Clean the ECG, correct its polarity, and detect and correct R-peaks."""
    cleaned = nk.ecg_clean(ecg, sampling_rate=fs)
    cleaned, _ = nk.ecg_invert(cleaned, sampling_rate=fs)
    peaks = nk.ecg_findpeaks(cleaned, method="nk", sampling_rate=fs)
    _, peaks = nk.signal_fixpeaks(peaks, sampling_rate=fs, iterative=True, method="Kubios")
    peaks = np.sort(np.asarray(peaks, dtype=int))
    return nk.signal_rate(peaks, desired_length=len(ecg), sampling_rate=fs), peaks


def rmssd(peaks, fs, n_samples, window=10):
    """RMSSD (ms) in centered windows every second; missing with fewer than 3 peaks."""
    time = np.arange(int((n_samples - 1) / fs) + 1, dtype=float)
    values = np.full(len(time), np.nan)
    for i, center in enumerate(time):
        start = round((center - window / 2) * fs)
        stop = start + window * fs
        if start < 0 or stop > n_samples:
            continue
        beats = peaks[np.searchsorted(peaks, start):np.searchsorted(peaks, stop)]
        if len(beats) >= 3:
            values[i] = np.sqrt(np.mean(np.diff(np.diff(beats) / fs * 1000) ** 2))
    return time, values


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("edf", type=Path)
    parser.add_argument("output", type=Path, help="HDF5 file; other signals already in it are kept")
    parser.add_argument("--channel", help="name of the ECG channel (detected automatically by default)")
    args = parser.parse_args()

    ecg, fs = read_ecg(args.edf, args.channel)
    heart_rate, peaks = heart_rate_and_peaks(ecg, fs)
    heart_rate = resample_poly(heart_rate, up=10, down=fs)
    rmssd_time, rmssd_values = rmssd(peaks, fs, len(ecg))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.output, "a") as h5:
        for name, values in {"hr": heart_rate, "hr_time_s": np.arange(len(heart_rate)) / 10,
                             "rmssd": rmssd_values, "rmssd_time_s": rmssd_time}.items():
            h5.create_dataset(name, data=values.astype("float32"))
    print(f"Wrote {args.output}")
