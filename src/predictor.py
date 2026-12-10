"""Serve predictions: shared by the API and the Streamlit app.

Loading builds the running `History` once (a fraction of a second), so each
prediction is a dictionary lookup plus a few model calls -- well under 200 ms.
"""
from __future__ import annotations

import joblib
import pandas as pd

from src.config import ACTIVE_TEAMS, DISCLAIMER, MODEL_PATH
from src.data import clean_team, clean_venue, load_matches
from src.features import Fixture, History, Record

TOO_CLOSE = 0.02   # within 2 points of 50% -> no favourite is named


def _pct(record: Record) -> str:
    return f"{record.wins / record.played:.0%}" if record.played else "n/a"


def _wl(record: Record) -> str:
    return f"{record.wins}-{record.played - record.wins}"


class Predictor:
    def __init__(self, model_path=MODEL_PATH, matches: pd.DataFrame | None = None):
        matches = load_matches() if matches is None else matches
        self.model = joblib.load(model_path)
        self.history = History(matches)
        self.teams = ACTIVE_TEAMS
        self.venues = sorted(matches["venue"].unique())

    def predict(self, team1: str, team2: str, venue: str, toss_winner: str,
                toss_decision: str, is_playoff: bool = False) -> dict:
        fixture = self._fixture(team1, team2, venue, toss_winner, toss_decision, is_playoff)
        X = pd.DataFrame([self.history.features(fixture)])
        p = float(self.model.predict_proba(X)[0])
        t1, t2 = fixture.team1, fixture.team2
        favourite = None if abs(p - 0.5) < TOO_CLOSE else (t1 if p > 0.5 else t2)
        return {
            "team1": t1,
            "team2": t2,
            "team1_win_probability": round(p, 3),
            "team2_win_probability": round(1 - p, 3),
            "favourite": favourite,
            "factors": self._factors(fixture, X, p),
            "model": self.model.name,
            "disclaimer": DISCLAIMER,
        }

    # -- helpers -------------------------------------------------------------
    def _fixture(self, team1, team2, venue, toss_winner, toss_decision, is_playoff) -> Fixture:
        team1, team2, toss_winner = clean_team(team1), clean_team(team2), clean_team(toss_winner)
        for team in (team1, team2):
            if team not in self.teams:
                raise ValueError(f"Unknown team '{team}'. Choose from: {', '.join(self.teams)}")
        if team1 == team2:
            raise ValueError("team1 and team2 must be different teams")
        if toss_winner not in (team1, team2):
            raise ValueError("toss_winner must be team1 or team2")
        if toss_decision not in ("bat", "field"):
            raise ValueError("toss_decision must be 'bat' or 'field'")
        return Fixture(team1, team2, clean_venue(venue), toss_winner, toss_decision,
                       self.history.latest_season, is_playoff)

    def _impact(self, X: pd.DataFrame, p: float, feature: str) -> float:
        """Points of team1 win probability this feature adds vs. a neutral value."""
        neutral = X.copy()
        neutral[feature] = 0.0
        return 100 * (p - float(self.model.predict_proba(neutral)[0]))

    def _factors(self, f: Fixture, X: pd.DataFrame, p: float) -> list[dict]:
        h, t1, t2 = self.history, f.team1, f.team2
        chaser = t2 if f.bat_first == t1 else t1
        chase = h.chase[f.venue]
        described = {
            "overall_diff": ("All-time record",
                             f"{t1} {_wl(h.overall[t1])} ({_pct(h.overall[t1])}), "
                             f"{t2} {_wl(h.overall[t2])} ({_pct(h.overall[t2])})"),
            "form_diff": ("Recent form",
                          f"Last {len(h.recent[t1])}: {t1} won {sum(h.recent[t1])}; "
                          f"last {len(h.recent[t2])}: {t2} won {sum(h.recent[t2])}"),
            "season_diff": (f"Season {f.season}",
                            f"{t1} {_wl(h.season[t1, f.season])}, {t2} {_wl(h.season[t2, f.season])}"),
            "venue_diff": (f"At {f.venue}",
                           f"{t1} {_wl(h.venue[t1, f.venue])}, {t2} {_wl(h.venue[t2, f.venue])}"),
            "h2h_edge": ("Head-to-head", f"{t1} {_wl(h.h2h[t1, t2])} against {t2}"
                         if h.h2h[t1, t2].played else "First meeting"),
            "toss_edge": ("Toss", f"{f.toss_winner} won the toss and chose to {f.toss_decision}"),
            "chase_edge": ("Chasing at this ground",
                           f"Teams batting second have won {_pct(chase)} of {chase.played} "
                           f"matches here. Batting second: {chaser}"),
            "experience_diff": ("IPL experience",
                                f"{t1} {h.overall[t1].played} matches, {t2} {h.overall[t2].played}"),
        }
        factors = []
        for feature, (name, detail) in described.items():
            used = feature in self.model.features
            value = float(X.at[0, feature])
            lean = self._impact(X, p, feature) if used else value
            factors.append({
                "name": name,
                "detail": detail,
                "favours": None if abs(lean) < 1e-3 else (t1 if lean > 0 else t2),
                "used_by_model": used,
                "impact_points": round(abs(lean), 1) if used else None,
            })
        # Model drivers first (largest effect first), then context-only facts.
        return sorted(factors, key=lambda r: (not r["used_by_model"], -(r["impact_points"] or 0)))
