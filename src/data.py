"""Load matches.csv and clean team / venue names."""
from __future__ import annotations

import pandas as pd

from src.config import MATCHES_CSV, TEAM_ALIASES, VENUE_ALIASES


def clean_team(name: str) -> str:
    name = name.strip()
    return TEAM_ALIASES.get(name, name)


def clean_venue(name: str) -> str:
    name = name.split(",")[0].strip()
    return VENUE_ALIASES.get(name, name)


def load_matches(path=MATCHES_CSV) -> pd.DataFrame:
    """One row per decided match, sorted by date.

    Adds: `season` (int year), `bat_first` (team batting first), `is_playoff`.
    Matches with no result are dropped.
    """
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.dropna(subset=["date", "team1", "team2", "winner"]).copy()

    for col in ["team1", "team2", "toss_winner", "winner"]:
        df[col] = df[col].map(clean_team)
    df["venue"] = df["venue"].map(clean_venue)

    df["season"] = df["date"].dt.year        # "2020/21" etc. -> calendar year played
    df["is_playoff"] = df["match_type"].ne("League")
    toss_loser = df["team1"].where(df["toss_winner"] != df["team1"], df["team2"])
    df["bat_first"] = df["toss_winner"].where(df["toss_decision"] == "bat", toss_loser)

    columns = ["id", "date", "season", "venue", "team1", "team2",
               "toss_winner", "toss_decision", "bat_first", "is_playoff", "winner"]
    return df[columns].sort_values(["date", "id"]).reset_index(drop=True)
