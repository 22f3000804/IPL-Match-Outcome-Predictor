"""Train and compare LR / RF / XGBoost on leakage-safe IPL features.

Uses a chronological holdout: matches from the last two seasons are the test
set; everything earlier is train. Inside the training set we use TimeSeriesSplit
for cross-validation so rolling features never see the future.
"""
from __future__ import annotations
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, brier_score_loss, classification_report,
    f1_score, log_loss, roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import MODELS_DIR, RANDOM_STATE
from src.data.load import load_matches
from src.features.build_features import (
    build_feature_table, FEATURE_COLUMNS, CATEGORICAL_COLUMNS,
)

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False


TEST_SEASONS = {"2023", "2024"}


def _split(features: pd.DataFrame):
    test_mask = features["season"].astype(str).isin(TEST_SEASONS)
    train = features.loc[~test_mask].copy()
    test = features.loc[test_mask].copy()
    return train, test


def _make_preprocessor():
    num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat = Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num, FEATURE_COLUMNS),
        ("cat", cat, CATEGORICAL_COLUMNS),
    ])


def _models():
    out = {
        "logreg": LogisticRegression(max_iter=2000, C=1.0, random_state=RANDOM_STATE),
        "random_forest": RandomForestClassifier(
            n_estimators=400, max_depth=8, min_samples_leaf=4,
            n_jobs=-1, random_state=RANDOM_STATE,
        ),
    }
    if HAS_XGB:
        out["xgboost"] = XGBClassifier(
            n_estimators=400, max_depth=4, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9,
            eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1,
        )
    return out


def _evaluate(name, pipe, X_test, y_test):
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "model": name,
        "accuracy": float(accuracy_score(y_test, pred)),
        "f1": float(f1_score(y_test, pred)),
        "auc": float(roc_auc_score(y_test, proba)),
        "log_loss": float(log_loss(y_test, proba)),
        "brier": float(brier_score_loss(y_test, proba)),
    }


def main():
    matches = load_matches()
    feats = build_feature_table(matches)
    train, test = _split(feats)
    print(f"Train: {len(train)}  Test: {len(test)}  (test seasons: {sorted(TEST_SEASONS)})")
    print(f"Train win rate (team1): {train['y'].mean():.3f}   Test: {test['y'].mean():.3f}")

    X_train, y_train = train[FEATURE_COLUMNS + CATEGORICAL_COLUMNS], train["y"]
    X_test, y_test = test[FEATURE_COLUMNS + CATEGORICAL_COLUMNS], test["y"]

    pre = _make_preprocessor()
    tscv = TimeSeriesSplit(n_splits=5)

    results = []
    pipes = {}
    for name, est in _models().items():
        pipe = Pipeline([("pre", pre), ("clf", est)])
        cv = cross_val_score(pipe, X_train, y_train, cv=tscv, scoring="accuracy", n_jobs=-1)
        pipe.fit(X_train, y_train)
        m = _evaluate(name, pipe, X_test, y_test)
        m["cv_accuracy_mean"] = float(cv.mean())
        m["cv_accuracy_std"] = float(cv.std())
        results.append(m)
        pipes[name] = pipe
        print(f"  {name:14s}  cv_acc={cv.mean():.3f}±{cv.std():.3f}  "
              f"test_acc={m['accuracy']:.3f}  f1={m['f1']:.3f}  auc={m['auc']:.3f}")

    leaderboard = pd.DataFrame(results).sort_values("accuracy", ascending=False)
    best_name = leaderboard.iloc[0]["model"]
    best_pipe = pipes[best_name]
    print("\nBest:", best_name)
    print(classification_report(y_test, best_pipe.predict(X_test)))

    joblib.dump(best_pipe, MODELS_DIR / "model.pkl")
    leaderboard.to_csv(MODELS_DIR / "leaderboard.csv", index=False)
    with open(MODELS_DIR / "model_meta.json", "w") as f:
        json.dump({
            "best_model": best_name,
            "feature_columns": FEATURE_COLUMNS,
            "categorical_columns": CATEGORICAL_COLUMNS,
            "test_seasons": sorted(TEST_SEASONS),
            "metrics": leaderboard.to_dict(orient="records"),
        }, f, indent=2)
    print(f"\nSaved {MODELS_DIR / 'model.pkl'}")


if __name__ == "__main__":
    main()
