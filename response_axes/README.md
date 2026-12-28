# Response axes

The 42 published axes: three principal components for each of 14 combinations of signal and
sleep background. They were derived in SHHS, MrOS, MESA and SOF without using any outcome or MGH data
(Fig. 2a of the [paper](https://doi.org/10.64898/2026.12.14.26370163)).

`axes.csv` has one row per time point.

| Column | Meaning |
| --- | --- |
| `signal`, `background` | Signal and sleep background (NREM or REM) of the respiratory events |
| `time_s` | Seconds from respiratory event termination |
| `mean` | Mean standardized response across the four cohorts |
| `PC1`, `PC2`, `PC3` | Principal component functions |

`scaling.csv` has one row per axis.

| Column | Meaning |
| --- | --- |
| `smoothing_parameter` | Roughness penalty applied to a response before projection |
| `lower`, `upper` | 1st and 99th percentiles of the scores, used as winsorization limits |
| `mean`, `sd` | Mean and standard deviation of the winsorized scores |
| `variance_explained` | Share of the response variance explained by the component |

A score is calculated in four steps: smooth the standardized response, subtract `mean`, integrate the product with the component
over time, then winsorize and standardize the result. `ResponseAxes.project` in
[`tmoss/axes.py`](../tmoss/axes.py) does this.

| Signal | Meaning |
| --- | --- |
| `arousal`, `spindle` | Probability of an arousal or a sleep spindle in each second |
| `hr` | Heart rate |
| `rmssd_10s` | Heart rate variability: RMSSD in 10-s windows |
| `spo2` | Oxygen saturation |
| `stage_prob_N3`, `stage_prob_REM`, `stage_prob_WAKE` | Probability of N3 sleep, REM sleep and wakefulness |
