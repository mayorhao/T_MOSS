# T-MOSS

Code and response axes for the paper

> Fan J, Westover MB, Mullington JM, *et al.* **T-MOSS: Temporal responses to recurrent perturbations
> provide new dimensions of sleep.** medRxiv (2026).
> [doi:10.64898/2026.12.14.26370163](https://doi.org/10.64898/2026.12.14.26370163)

T-MOSS (Temporal responses of Multi-Organ Sleep to Stressor) treats apneas and hypopneas as
repeated perturbations of sleep. It measures how arousal, sleep spindles, heart rate, RMSSD, oxygen saturation
and sleep-stage probabilities change from 5 s before to 30 s after each event ends, separately
in NREM and REM sleep. Functional principal component analysis summarizes the 14 responses as
42 **response axes**. The axes were derived in four community-based cohorts (SHHS, MrOS, MESA and SOF) and
applied unchanged to an independent clinical cohort (MGH).

With this repository you can

- score new sleep recordings on the published [response axes](response_axes/README.md), and
- repeat the analyses of the paper, given access to the cohort data.

## Analyses

| Step | Script | Analysis | Paper |
| --- | --- | --- | --- |
| 1 | `01_extract_responses.py` | Event-locked responses, standardized against 2,000 sets of reference windows | Methods |
| 2 | `02_fit_response_axes.py` | Response axes and their reproducibility across cohorts | Fig. 2a,b |
| 3 | `03_project_scores.py` | Scores of any cohort on the published axes | Methods |
| 4 | `04_response_similarity.py` | Similarity between responses of the same participant | Fig. 2c,d |
| 5 | `05_sleep_metric_correlations.py` | Correlation with age, BMI and conventional sleep metrics | Fig. 3 |
| 6 | `06_mortality_cox.py` | All-cause and cardiovascular mortality within each cohort | Fig. 4a, Extended Data Fig. 3 |
| 7 | `07_mortality_secondary_cox.py` | Nonlinearity, interaction with sex, and NREM versus REM axes | Results, Extended Data Fig. 4 |
| 8 | `08_mortality_meta_analysis.R` | Meta-analysis of steps 6 and 7 | Fig. 4a, Extended Data Figs. 3 and 4 |
| 9 | `09_mortality_replication.py` | Replication of the mortality associations in MGH | Fig. 4a |
| 10 | `10_prevalent_disease.py` | Phenome-wide association with prevalent disease in MGH | Fig. 5 |
| 11 | `11_incident_disease.py` | Association with incident disease in MGH | Fig. 6a,b |
| 12 | `12_incremental_prediction.R` | Added value for five-year disease prediction in MGH | Fig. 6c,d |

The scripts are in `scripts/` and use the functions in `tmoss/`. All study parameters are in
[`tmoss/design.py`](tmoss/design.py). `ecg/` computes heart rate and RMSSD from an ECG.

The scripts write result tables; code that draws the figures is not included. The analyses
in Extended Data Figs. 1, 2 and 5–8 (morphology, correlations between scores, adjustment for hypoxic burden,
split-half reliability and manual annotations) are not included either.

## Installation

The code runs on a standard computer with [conda](https://docs.conda.io); no GPU is needed.
It was tested on Linux with Python 3.9 and R 4.2.3.

```bash
git clone https://github.com/mayorhao/T_MOSS.git
cd T_MOSS
conda env create -f environment.yml
conda env create -f environment-r.yml
```

## Demo

The demo runs all steps on small synthetic cohorts, in about 2 minutes with 8 processes:

```bash
bash demo/run_demo.sh 8
```

The synthetic data link a higher NREM arousal PC1 to death and disease. The demo ends
with `Demo passed` when all steps have run and this association has been recovered. Result
tables are written to `demo/results/`.

## Scoring your own recordings

1. Prepare the events and signals of each recording as described in
   [`docs/data_format.md`](docs/data_format.md). The paper used the following software:

   | Input | Software |
   | --- | --- |
   | Respiratory events, arousals and sleep stages | [CAISR](https://github.com/bdsp-core/CAISR-App) ([paper](https://doi.org/10.1093/sleep/zsaf134)) |
   | Sleep-stage probabilities | [U-Sleep](https://doi.org/10.1038/s41746-021-00440-5), run with [SLEEPYLAND](https://github.com/biomedical-signal-processing/sleepyland) ([paper](https://doi.org/10.1038/s41746-025-02237-2)) |
   | Sleep spindles | [Luna](https://github.com/remnrem/luna-base) ([method](https://doi.org/10.1038/ncomms15930)) |
   | Heart rate and RMSSD | [NeuroKit2](https://github.com/neuropsychology/NeuroKit), with `ecg/extract_hr_rmssd.py` |

2. Compute the responses and project them onto the published axes:

   ```bash
   conda run -n tmoss python scripts/01_extract_responses.py data results --cohort mycohort --jobs 8
   conda run -n tmoss python scripts/03_project_scores.py data results --cohort mycohort
   ```

The scores are in `results/scores/mycohort.csv`. One unit is one standard deviation in the
four community-based cohorts. A recording is scored when it has at least 300 minutes in bed and, for the given
sleep background, at least 10 respiratory events and a sufficiently complete response curve.
`mycohort_eligibility.csv` counts the exclusions.

## Repeating the analyses of the paper

Place the data of the five cohorts under `data/` as described in
[`docs/data_format.md`](docs/data_format.md), then run the scripts in order. Each script
states its inputs, outputs and command at the top.

Models of mortality and disease include one axis at a time and are adjusted for age, sex, race, BMI,
apnea–hypopnea index, total sleep time, time with SpO₂ below 90%, arousal index, and the
percentage of NREM sleep (NREM axes) or REM sleep (REM axes). Step 6 also fits models adjusted
for age, sex, race and BMI only.

With 40 processes, step 11 takes about 10 minutes and steps 10 and 12 a few minutes each; the other
analyses of tables take less than a minute. Small numerical differences are expected in two places: the bootstrap
in step 2 uses random resampling, and robust standard errors of the Cox models can differ in the fifth
decimal place when the rows of a cohort table are in a different order, because of tied follow-up times.

## Data availability

This repository contains no participant data. The data are available from the original cohorts, subject to their approval:
SHHS and MESA from the [National Sleep Research Resource](https://sleepdata.org), MrOS from
[MrOS Online](https://mrosonline.ucsf.edu), SOF from [SOF Online](https://sofonline.ucsf.edu), and MGH as part of the
[Human Sleep Project](https://bdsp.io/content/hsp/).

## Citation

Please cite the [paper](https://doi.org/10.64898/2026.12.14.26370163); see [`CITATION.cff`](CITATION.cff).

## License

`ecg/extract_hr_rmssd.py` is adapted from CAISR and is distributed under
[CC BY-NC 4.0](ecg/LICENSE).
