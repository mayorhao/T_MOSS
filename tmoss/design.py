"""Study design: signals, sleep backgrounds, eligibility rules and covariates."""

# Response window in seconds relative to respiratory event termination (time 0).
WINDOW_START, WINDOW_END = -5, 30

# Sampling rate (Hz) of each signal.
SAMPLING_RATE = {
    "arousal": 1,          # presence of an arousal, 1-s bins
    "spindle": 1,          # presence of a sleep spindle, 1-s bins
    "hr": 10,              # heart rate (beats/min)
    "rmssd_10s": 1,        # RMSSD in centered 10-s windows (ms)
    "spo2": 1,             # oxygen saturation (%)
    "stage_prob_N3": 2,    # sleep-stage probabilities
    "stage_prob_REM": 2,
    "stage_prob_WAKE": 2,
}

# Responses are analyzed separately for events in NREM and in REM sleep.
BACKGROUND_STAGES = {"NREM": ["N1", "N2", "N3"], "REM": ["REM"]}

# Spindles and N3 probability are not physiologically meaningful in REM sleep.
SCENARIOS = [
    (signal, background)
    for signal in SAMPLING_RATE
    for background in BACKGROUND_STAGES
    if (signal, background) not in {("spindle", "REM"), ("stage_prob_N3", "REM")}
]
COMPONENTS = ["PC1", "PC2", "PC3"]

# Sets of reference windows used to standardize each response.
N_REFERENCES = 2000
SEED = 0

# Recording and response eligibility.
MIN_TIME_IN_BED = 300        # minutes
MIN_EVENTS = 10              # respiratory events per recording and background
MAX_MISSING_FRACTION = 0.15  # of the response curve
MAX_MISSING_SECONDS = 2      # longest gap in the response curve

# Cohorts. MGH is used only for external validation.
DEVELOPMENT_COHORTS = ["shhs", "mros", "mesa", "sof"]
EXTERNAL_COHORT = "mgh"

# Covariates. Sex is omitted where it does not vary (MrOS and SOF).
DEMOGRAPHICS = ["age", "bmi", "sex", "race"]
SLEEP_METRICS = ["ahi", "tst_min", "t90_pct", "arousal_index"]
STAGE_PERCENTAGE = {"NREM": "nrem_pct", "REM": "rem_pct"}


def full_adjustment(background):
    """Covariates of the main analyses: demographics and conventional sleep metrics."""
    return DEMOGRAPHICS + SLEEP_METRICS + [STAGE_PERCENTAGE[background]]


# Sleep apnea Phecodes are excluded as outcomes to avoid circularity.
APNEA_PHECODES = ["327.3", "327.31", "327.32"]
MIN_CASES = 20               # outcomes need more than this many cases or events
