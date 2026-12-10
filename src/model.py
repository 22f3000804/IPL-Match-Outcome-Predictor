"""Symmetric, calibrated win-probability model.

Symmetry: the classifier is trained on every match twice (once from each team's
side) and at prediction time we average both views, so
P(A beats B) = 1 - P(B beats A) exactly, whatever the classifier.

Calibration: Platt scaling on the logit with no intercept,
p = sigmoid(scale * logit(p_raw)), fitted on out-of-fold predictions. Dropping the
intercept keeps the symmetry; `scale` < 1 softens over-confident models.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.config import RANDOM_STATE
from src.features import FEATURES, SYMMETRIC_FEATURES

EPS = 1e-6


def candidate_models() -> dict:
    """Fresh, unfitted classifiers to compare. Kept small: ~1,000 matches of data."""
    return {
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(alpha=10.0)),
        "random_forest": RandomForestClassifier(
            n_estimators=300, max_depth=5, min_samples_leaf=25,
            n_jobs=-1, random_state=RANDOM_STATE),
        "xgboost": XGBClassifier(
            n_estimators=200, max_depth=2, learning_rate=0.03, subsample=0.8,
            random_state=RANDOM_STATE, n_jobs=-1),
    }


def swap_teams(X: pd.DataFrame) -> pd.DataFrame:
    """The same matches seen from team2's side: flip every antisymmetric feature."""
    flipped = X.copy()
    cols = [c for c in X.columns if c not in SYMMETRIC_FEATURES]
    flipped[cols] = -flipped[cols]
    return flipped


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


class WinProbabilityModel:
    """P(team1 wins), from the given subset of FEATURES."""

    def __init__(self, classifier, features: list[str] = FEATURES, name: str = ""):
        self.classifier = classifier
        self.features = list(features)
        self.name = name
        self.scale = 1.0

    def fit(self, X: pd.DataFrame, y) -> WinProbabilityModel:
        y = np.asarray(y)
        X = X[self.features]
        X_both = pd.concat([X, swap_teams(X)], ignore_index=True)
        self.classifier.fit(X_both, np.r_[y, 1 - y])
        return self

    def raw_proba(self, X: pd.DataFrame) -> np.ndarray:
        X = X[self.features]
        p_team1 = self.classifier.predict_proba(X)[:, 1]
        p_team2 = self.classifier.predict_proba(swap_teams(X))[:, 1]
        return (p_team1 + 1 - p_team2) / 2

    def calibrate(self, raw_p, y) -> WinProbabilityModel:
        """Fit the Platt scale on held-out raw probabilities (both team orders)."""
        z = _logit(np.asarray(raw_p))
        y = np.asarray(y)
        platt = LogisticRegression(fit_intercept=False, alpha=1e-6)
        platt.fit(np.r_[z, -z].reshape(-1, 1), np.r_[y, 1 - y])
        self.scale = float(platt.coef_[0, 0])
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return 1 / (1 + np.exp(-self.scale * _logit(self.raw_proba(X))))
