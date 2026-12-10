"""Leakage-safe pre-match features.

`History` keeps running win/loss records. Matches are replayed in date order and
each match's features are read *before* its result is added, so a feature can
never see the match it describes or anything after it. The same object serves
live predictions: it is built once from all known matches and then queried.

Every feature is written from team1's point of view and is either
  * antisymmetric -- swapping team1/team2 flips its sign (e.g. form difference), or
  * symmetric     -- unchanged by the swap (match context such as "is playoff").
That makes it cheap to enforce P(A beats B) = 1 - P(B beats A) in the model.
"""
from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass, replace

import pandas as pd

from src.config import FORM_WINDOW, SHRINK_K

FEATURES = [
    "form_diff",        # win rate over the last 5 matches, team1 - team2
    "season_diff",      # win rate so far this season
    "overall_diff",     # all-time win rate
    "venue_diff",       # win rate at this ground
    "h2h_edge",         # team1's head-to-head win rate vs team2, minus 0.5
    "toss_edge",        # +1 if team1 won the toss, -1 otherwise
    "chase_edge",       # how much this ground favours the side team1 bats on
    "experience_diff",  # log(matches played), team1 - team2 (cold-start signal)
    "is_playoff",       # knockout match (symmetric)
]
SYMMETRIC_FEATURES = ["is_playoff"]


@dataclass(frozen=True)
class Fixture:
    """What is known about a match at the toss."""
    team1: str
    team2: str
    venue: str
    toss_winner: str
    toss_decision: str      # "bat" or "field"
    season: int
    is_playoff: bool = False

    @property
    def bat_first(self) -> str:
        if self.toss_decision == "bat":
            return self.toss_winner
        return self.team2 if self.toss_winner == self.team1 else self.team1

    def swapped(self) -> Fixture:
        return replace(self, team1=self.team2, team2=self.team1)


class Record:
    """Wins out of matches played, with a rate shrunk toward 50% for small samples."""
    __slots__ = ("wins", "played")

    def __init__(self):
        self.wins = 0
        self.played = 0

    def add(self, won: bool) -> None:
        self.wins += int(won)
        self.played += 1

    def rate(self, k: float = SHRINK_K, prior: float = 0.5) -> float:
        return (self.wins + prior * k) / (self.played + k)


class History:
    def __init__(self, matches: pd.DataFrame | None = None):
        self.recent = defaultdict(lambda: deque(maxlen=FORM_WINDOW))  # team -> last results
        self.overall = defaultdict(Record)   # team
        self.season = defaultdict(Record)    # (team, season)
        self.venue = defaultdict(Record)     # (team, venue)
        self.h2h = defaultdict(Record)       # (team, opponent)
        self.chase = defaultdict(Record)     # venue -> did the chasing side win
        self.chase_all = Record()            # same, across every ground
        self.latest_season = None
        if matches is not None:
            for row in matches.itertuples(index=False):
                self.add(fixture_from_row(row), row.winner)

    # -- reading -----------------------------------------------------------
    def form(self, team: str) -> Record:
        record = Record()
        for won in self.recent[team]:
            record.add(won)
        return record

    def features(self, f: Fixture) -> dict[str, float]:
        t1, t2 = f.team1, f.team2
        team1_chases = f.bat_first == t2
        # Grounds with little history fall back to the league-wide chasing record.
        chase_rate = self.chase[f.venue].rate(prior=self.chase_all.rate())
        return {
            "form_diff": self.form(t1).rate(k=1) - self.form(t2).rate(k=1),
            "season_diff": self.season[t1, f.season].rate() - self.season[t2, f.season].rate(),
            "overall_diff": self.overall[t1].rate() - self.overall[t2].rate(),
            "venue_diff": self.venue[t1, f.venue].rate() - self.venue[t2, f.venue].rate(),
            "h2h_edge": self.h2h[t1, t2].rate() - 0.5,
            "toss_edge": 1.0 if f.toss_winner == t1 else -1.0,
            "chase_edge": (chase_rate - 0.5) * (1 if team1_chases else -1),
            "experience_diff": math.log1p(self.overall[t1].played) - math.log1p(self.overall[t2].played),
            "is_playoff": float(f.is_playoff),
        }

    # -- writing -----------------------------------------------------------
    def add(self, f: Fixture, winner: str) -> None:
        for team, opp in [(f.team1, f.team2), (f.team2, f.team1)]:
            won = winner == team
            self.recent[team].append(won)
            self.overall[team].add(won)
            self.season[team, f.season].add(won)
            self.venue[team, f.venue].add(won)
            self.h2h[team, opp].add(won)
        self.chase[f.venue].add(winner != f.bat_first)
        self.chase_all.add(winner != f.bat_first)
        self.latest_season = f.season


def fixture_from_row(row) -> Fixture:
    return Fixture(row.team1, row.team2, row.venue, row.toss_winner,
                   row.toss_decision, int(row.season), bool(row.is_playoff))


def build_feature_table(matches: pd.DataFrame) -> pd.DataFrame:
    """One row per match: id, season, FEATURES, and y = 1 if team1 won."""
    history, rows = History(), []
    for row in matches.itertuples(index=False):
        fixture = fixture_from_row(row)
        rows.append({"id": row.id, "season": row.season,
                     **history.features(fixture), "y": int(row.winner == row.team1)})
        history.add(fixture, row.winner)
    return pd.DataFrame(rows)
