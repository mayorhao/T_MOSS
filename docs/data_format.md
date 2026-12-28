# Data format

```
data/
  <cohort>/                  shhs, mros, mesa, sof, mgh, or a new cohort
    events/<record_id>.csv   scored events of one recording
    signals/<record_id>.h5   signals of one recording
    cohort.csv               one row per recording
  mgh/
    prevalent_phecodes.csv   diagnoses before polysomnography
    incident_phecodes.csv    follow-up for new diagnoses
    phecodes.csv             names and categories of the diagnoses
```

`python demo/make_demo_data.py` writes a complete synthetic example to `demo/data/`.

## Events

One row per event, with times in seconds from the start of the recording.

| Column | Values |
| --- | --- |
| `event` | `respiratory` (apnea or hypopnea), `arousal`, `spindle`, or a sleep stage: `wake`, `N1`, `N2`, `N3`, `REM`, `unscored` |
| `start_s`, `end_s` | Start and end of the event |

Do not label respiratory effort-related arousals as `respiratory`. Arousals shorter than 3 s,
respiratory events shorter than 10 s, and respiratory events ending in wakefulness or unscored
time are ignored.

## Signals

| Dataset | Shape | Content |
| --- | --- | --- |
| `hr`, `hr_time_s` | (n,) | Heart rate (beats/min) at 10 Hz and its time axis |
| `rmssd`, `rmssd_time_s` | (n,) | RMSSD (ms) in centered 10-s windows at 1 Hz and its time axis |
| `spo2` | (n,) | Oxygen saturation (%) at 1 Hz, starting at 0 s |
| `stage_probability` | (n, 5) | Probabilities of wake, N1, N2, N3 and REM at 2 Hz; the first sample is centered at 0.25 s |

Mark missing samples as NaN. Signals that are absent from a file are skipped.

## Cohort table

Steps 2 to 4 need only `record_id` and `tib_min`.

| Column | Meaning |
| --- | --- |
| `record_id` | Unique identifier, identical to the file names |
| `tib_min` | Time in bed (minutes) |
| `age`, `bmi` | Years; kg/m² |
| `sex`, `race` | 1 = male, 2 = female; 1 = White, 2 = non-White |
| `ahi`, `arousal_index` | Events per hour of sleep |
| `tst_min` | Total sleep time (minutes) |
| `t90_pct` | Percentage of sleep time with SpO₂ below 90% |
| `nrem_pct`, `rem_pct` | Percentage of sleep time in NREM and REM sleep |
| `sleep_efficiency_pct`, `hypoxic_burden` | Sleep efficiency (%) and hypoxic burden (any unit, as only ranks are used); only for step 5 |
| `death`, `death_time` | All-cause death (1 = yes, 0 = censored) and follow-up time |
| `cvd_death`, `cvd_death_time` | Cardiovascular death (1 = yes, 0 = censored, 2 = death from another cause) and follow-up time; not needed for MGH |

The time unit is free within each development cohort. In MGH, follow-up is in days and starts
7 days after polysomnography. Participants with missing values in a model are left out of that model.
Extended Data Table 3 of the paper lists the source variables in each cohort.

## Diagnoses in MGH

Diagnoses are [Phecodes](https://phewascatalog.org) (version 1.2), dated by their first record.

- `prevalent_phecodes.csv`: `record_id` and one column per Phecode. 1 = first recorded before the
  day of polysomnography, 0 = not recorded before it, empty = first recorded on that day.
- `incident_phecodes.csv`: `record_id` and two columns per Phecode, `<phecode>_event` (1 = new
  diagnosis, 0 = censored) and `<phecode>_time` (days from the start of follow-up). Both are empty for
  participants who had the diagnosis before follow-up started.
- `phecodes.csv`: `phecode`, `name` and `category`.

Sleep apnea (327.3, 327.31 and 327.32) is excluded as an outcome. Prevalent diseases need more than 20
cases. Incident diseases need more than 20 events and an incidence above 1.5% among participants at risk.
