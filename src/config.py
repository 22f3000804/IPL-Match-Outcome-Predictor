"""Project-wide constants: paths, name clean-up maps, and modelling settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MATCHES_CSV = ROOT / "matches.csv"
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "model.pkl"
METRICS_PATH = MODELS_DIR / "metrics.json"
CALIBRATION_PLOT = MODELS_DIR / "calibration.png"

RANDOM_STATE = 42
FORM_WINDOW = 5          # "recent form" = last N matches
SHRINK_K = 4             # pseudo-matches pulling small-sample rates toward 50%
TEST_SEASONS = [2023, 2024]
CV_SEASONS = list(range(2013, 2023))   # rolling-origin validation seasons

# Renamed franchises -> current name. Deccan Chargers and Sunrisers Hyderabad are
# different franchises, so they are deliberately NOT merged.
TEAM_ALIASES = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Rising Pune Supergiant": "Rising Pune Supergiants",
}

# Teams playing in the current IPL (shown in the app / accepted by the API).
ACTIVE_TEAMS = [
    "Chennai Super Kings",
    "Delhi Capitals",
    "Gujarat Titans",
    "Kolkata Knight Riders",
    "Lucknow Super Giants",
    "Mumbai Indians",
    "Punjab Kings",
    "Rajasthan Royals",
    "Royal Challengers Bengaluru",
    "Sunrisers Hyderabad",
]

# Venue names are first cut at the first comma ("Wankhede Stadium, Mumbai" ->
# "Wankhede Stadium"); these then merge renamed / differently spelled grounds.
VENUE_ALIASES = {
    "M.Chinnaswamy Stadium": "M Chinnaswamy Stadium",
    "Feroz Shah Kotla": "Arun Jaitley Stadium",
    "Sardar Patel Stadium": "Narendra Modi Stadium",
    "Punjab Cricket Association Stadium": "Punjab Cricket Association IS Bindra Stadium",
    "Subrata Roy Sahara Stadium": "Maharashtra Cricket Association Stadium",
    "Zayed Cricket Stadium": "Sheikh Zayed Stadium",
}

DISCLAIMER = (
    "Win probabilities are estimates from historical patterns, not certainties: "
    "on recent seasons the favourite won only about 55-60% of the time. "
    "This tool is for fan engagement only and must not be used for betting or wagering."
)
