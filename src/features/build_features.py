"""Leakage-safe feature engineering for IPL match prediction.

Every team-level feature for a match dated `d` is computed using ONLY matches
played strictly before `d`. We achieve this by sorting chronologically and
shifting each team's series by 1 before any rolling/expanding aggregation.
"""
from __future__ import annotations
import pandas as pd
import numpy as np
from src.config import ROLLING_WINDOW


def _team_long(matches: pd.DataFrame) -> pd.DataFrame:
    """Expand each match into two rows (one per team) with `won` flag."""
    a = matches[["id", "date", "team1", "team2", "winner", "venue"]].rename(
        columns={"team1": "team", "team2": "opponent"}
    )
    b = matches[["id", "date", "team1", "team2", "winner", "venue"]].rename(
        columns={"team2": "team", "team1": "opponent"}
    )
    long = pd.concat([a, b], ignore_index=True)
    long["won"] = (long["team"] == long["winner"]).astype(int)
    return long.sort_values(["team", "date"]).reset_index(drop=True)


def _team_form_features(long: pd.DataFrame, window: int = ROLLING_WINDOW) -> pd.DataFrame:
    """Per (id, team): rolling form over last N, cumulative win rate, matches played."""
    g = long.groupby("team", group_keys=False)
    long = long.copy()
    long["form_n"] = g["won"].transform(
        lambda s: s.shift(1).rolling(window, min_periods=1).mean()
    )
    long["cum_winrate"] = g["won"].transform(lambda s: s.shift(1).expanding().mean())
    long["matches_played"] = g["won"].transform(lambda s: s.shift(1).expanding().count())
    return long[["id", "team", "form_n", "cum_winrate", "matches_played"]]


def _venue_features(long: pd.DataFrame) -> pd.DataFrame:
    """Per (id, team): cumulative win rate at the same venue, before this match."""
    long = long.sort_values(["team", "venue", "date"]).copy()
    g = long.groupby(["team", "venue"], group_keys=False)
    long["venue_winrate"] = g["won"].transform(lambda s: s.shift(1).expanding().mean())
    long["venue_matches"] = g["won"].transform(lambda s: s.shift(1).expanding().count())
    return long[["id", "team", "venue_winrate", "venue_matches"]]


def _h2h_features(matches: pd.DataFrame) -> pd.DataFrame:
    """For each match: team1's historical win rate vs team2 (before this match).

    We canonicalise the pair (alphabetical) so both perspectives share the same
    historical pool, then map the result back to the team1 viewpoint.
    """
    df = matches[["id", "date", "team1", "team2", "winner"]].copy()
    df["pair_a"] = np.where(df["team1"] < df["team2"], df["team1"], df["team2"])
    df["pair_b"] = np.where(df["team1"] < df["team2"], df["team2"], df["team1"])
    df["a_won"] = (df["winner"] == df["pair_a"]).astype(int)
    df = df.sort_values(["pair_a", "pair_b", "date"]).copy()
    g = df.groupby(["pair_a", "pair_b"], group_keys=False)
    df["pair_a_winrate_prior"] = g["a_won"].transform(
        lambda s: s.shift(1).expanding().mean()
    )
    df["h2h_matches"] = g["a_won"].transform(lambda s: s.shift(1).expanding().count())
    # convert to team1 perspective
    df["h2h_team1_winrate"] = np.where(
        df["team1"] == df["pair_a"], df["pair_a_winrate_prior"], 1 - df["pair_a_winrate_prior"]
    )
    return df[["id", "h2h_team1_winrate", "h2h_matches"]]


def build_feature_table(matches: pd.DataFrame) -> pd.DataFrame:
    """Return one row per match with engineered features and target `y`.

    y = 1 if team1 wins, 0 if team2 wins.
    """
    matches = matches.sort_values("date").reset_index(drop=True).copy()

    long = _team_long(matches)
    form = _team_form_features(long)
    venue = _venue_features(long)
    h2h = _h2h_features(matches)

    team_feats = form.merge(venue, on=["id", "team"], how="left")

    # split team feats into team1 / team2 perspectives
    t1 = team_feats.add_suffix("_t1").rename(columns={"id_t1": "id", "team_t1": "team1"})
    t2 = team_feats.add_suffix("_t2").rename(columns={"id_t2": "id", "team_t2": "team2"})

    out = matches.merge(t1, on=["id", "team1"], how="left").merge(
        t2, on=["id", "team2"], how="left"
    ).merge(h2h, on="id", how="left")

    out["toss_winner_is_team1"] = (out["toss_winner"] == out["team1"]).astype(int)
    out["toss_decision_field"] = (out["toss_decision"] == "field").astype(int)
    out["y"] = (out["winner"] == out["team1"]).astype(int)

    # difference / ratio features (often more predictive than raw)
    out["form_diff"] = out["form_n_t1"] - out["form_n_t2"]
    out["cum_winrate_diff"] = out["cum_winrate_t1"] - out["cum_winrate_t2"]
    out["venue_winrate_diff"] = out["venue_winrate_t1"] - out["venue_winrate_t2"]

    return out


FEATURE_COLUMNS = [
    "form_n_t1", "form_n_t2", "form_diff",
    "cum_winrate_t1", "cum_winrate_t2", "cum_winrate_diff",
    "venue_winrate_t1", "venue_winrate_t2", "venue_winrate_diff",
    "matches_played_t1", "matches_played_t2",
    "venue_matches_t1", "venue_matches_t2",
    "h2h_team1_winrate", "h2h_matches",
    "toss_winner_is_team1", "toss_decision_field",
]

CATEGORICAL_COLUMNS = ["team1", "team2", "venue", "city"]
