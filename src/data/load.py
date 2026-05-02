"""Load and clean the raw IPL CSVs."""
from __future__ import annotations
import pandas as pd
from src.config import RAW_MATCHES, RAW_DELIVERIES, TEAM_NAME_MAP


def _normalize_team(s: pd.Series) -> pd.Series:
    return s.replace(TEAM_NAME_MAP)


def load_matches() -> pd.DataFrame:
    df = pd.read_csv(RAW_MATCHES)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "team1", "team2", "winner"]).copy()
    # Drop matches with no result / D-L super-overs that have NaN winner already filtered.
    for col in ["team1", "team2", "winner", "toss_winner"]:
        df[col] = _normalize_team(df[col])
    df["season"] = df["season"].astype(str)
    df = df.sort_values("date").reset_index(drop=True)
    return df


def load_deliveries() -> pd.DataFrame:
    df = pd.read_csv(RAW_DELIVERIES)
    for col in ["batting_team", "bowling_team"]:
        df[col] = _normalize_team(df[col])
    return df
