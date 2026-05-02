from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT
RAW_MATCHES = DATA_DIR / "matches.csv"
RAW_DELIVERIES = DATA_DIR / "deliveries.csv"

MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)

PROCESSED_DIR = ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

ROLLING_WINDOW = 5
RANDOM_STATE = 42

TEAM_NAME_MAP = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Deccan Chargers": "Sunrisers Hyderabad",
    "Rising Pune Supergiant": "Rising Pune Supergiants",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
}

KNOWN_TEAMS = [
    "Chennai Super Kings",
    "Delhi Capitals",
    "Gujarat Lions",
    "Gujarat Titans",
    "Kochi Tuskers Kerala",
    "Kolkata Knight Riders",
    "Lucknow Super Giants",
    "Mumbai Indians",
    "Pune Warriors",
    "Punjab Kings",
    "Rajasthan Royals",
    "Rising Pune Supergiants",
    "Royal Challengers Bengaluru",
    "Sunrisers Hyderabad",
]
