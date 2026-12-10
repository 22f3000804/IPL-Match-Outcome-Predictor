"""Train, compare, calibrate, evaluate and save the IPL win-probability model.

    python -m src.train

Steps
  1. Build leakage-safe features for every match.
  2. Rolling season cross-validation on the development seasons: for each
     validation season, train on all earlier seasons.
     a. Pick features greedily (keep a feature only if it lowers CV log-loss).
     b. Pick the classifier with the lowest CV log-loss on those features.
  3. Fit the calibration scale on the winner's out-of-fold predictions.
  4. Score once on the untouched holdout seasons, next to two baselines.
  5. Refit on every season and save models/model.pkl + models/metrics.json.
Retrain once before each new season, after appending last season to matches.csv.
"""
from __future__ import annotations

import json

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, log_loss, roc_auc_score

from src.config import (CALIBRATION_PLOT, CV_SEASONS, METRICS_PATH, MODEL_PATH,
                        MODELS_DIR, RANDOM_STATE, TEST_SEASONS)
from src.data import load_matches
from src.features import FEATURES, SYMMETRIC_FEATURES, build_feature_table
from src.model import WinProbabilityModel, candidate_models

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COIN_FLIP_LOG_LOSS = float(np.log(2))


def score(y, p) -> dict:
    y, p = np.asarray(y), np.clip(np.asarray(p), 1e-6, 1 - 1e-6)
    pred = (p >= 0.5).astype(int)
    return {
        "accuracy": accuracy_score(y, pred),
        "f1_macro": f1_score(y, pred, average="macro"),
        "roc_auc": roc_auc_score(y, p),
        "brier": brier_score_loss(y, p),
        "log_loss": log_loss(y, p),
    }


def rolling_cv(model_name: str, features: list[str], data: pd.DataFrame):
    """Out-of-fold raw probabilities and labels for every match in CV_SEASONS."""
    preds, labels = [], []
    for season in CV_SEASONS:
        train, valid = data[data["season"] < season], data[data["season"] == season]
        model = WinProbabilityModel(candidate_models()[model_name], features)
        preds.append(model.fit(train, train["y"]).raw_proba(valid))
        labels.append(valid["y"].to_numpy())
    return np.concatenate(preds), np.concatenate(labels)


def select_features(data: pd.DataFrame) -> list[str]:
    """Greedy forward selection with logistic regression on CV log-loss.

    Only ~1,000 matches exist and most signals are weak, so a feature earns its
    place only if it measurably improves held-out predictions.
    """
    chosen, best_loss = [], COIN_FLIP_LOG_LOSS
    candidates = [f for f in FEATURES if f not in SYMMETRIC_FEATURES]
    while candidates:
        losses = {f: log_loss(*rolling_cv("logistic_regression", chosen + [f], data)[::-1])
                  for f in candidates}
        feature, loss = min(losses.items(), key=lambda kv: kv[1])
        if loss > best_loss - 1e-4:
            break
        print(f"  + {feature:16s} CV log-loss {loss:.4f}")
        chosen.append(feature)
        candidates.remove(feature)
        best_loss = loss
    return chosen


def baselines(dev: pd.DataFrame, test: pd.DataFrame) -> dict:
    """The bar the model has to beat."""
    majority = np.full(len(test), dev["y"].mean())
    # "Team with the better all-time win rate wins", as a soft probability.
    better_record = np.clip(0.5 + test["overall_diff"], 0.05, 0.95)
    return {"baseline_majority_class": score(test["y"], majority),
            "baseline_better_win_rate": score(test["y"], better_record)}


def permutation_importance(model, X: pd.DataFrame, y, repeats: int = 30) -> dict:
    """Mean rise in log-loss when one model feature is shuffled (bigger = more important)."""
    rng = np.random.default_rng(RANDOM_STATE)
    base = log_loss(y, model.predict_proba(X))
    importance = {}
    for col in model.features:
        losses = []
        for _ in range(repeats):
            shuffled = X.copy()
            shuffled[col] = rng.permutation(shuffled[col].to_numpy())
            losses.append(log_loss(y, model.predict_proba(shuffled)))
        importance[col] = float(np.mean(losses) - base)
    return dict(sorted(importance.items(), key=lambda kv: -kv[1]))


def plot_calibration(y, p, path) -> list[dict]:
    frac_won, mean_pred = calibration_curve(y, p, n_bins=5, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "--", color="grey", label="perfectly calibrated")
    ax.plot(mean_pred, frac_won, "o-", label=f"model (holdout {TEST_SEASONS[0]}-{TEST_SEASONS[-1]})")
    ax.set(xlabel="predicted P(team1 wins)", ylabel="actual team1 win rate",
           xlim=(0, 1), ylim=(0, 1), title="Calibration curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return [{"predicted": round(float(a), 3), "actual": round(float(b), 3)}
            for a, b in zip(mean_pred, frac_won)]


def print_table(title: str, rows: dict) -> None:
    print(f"\n{title}")
    print(pd.DataFrame(rows).T.round(3).to_string())


def main() -> None:
    table = build_feature_table(load_matches())
    dev = table[~table["season"].isin(TEST_SEASONS)]
    test = table[table["season"].isin(TEST_SEASONS)]
    print(f"Matches: {len(table)}  development: {len(dev)}  holdout {TEST_SEASONS}: {len(test)}")

    # 2a. features
    print(f"\nFeature selection (rolling CV {CV_SEASONS[0]}-{CV_SEASONS[-1]}, coin flip = {COIN_FLIP_LOG_LOSS:.4f})")
    features = select_features(dev) or ["overall_diff"]

    # 2b. classifier
    oof = {name: rolling_cv(name, features, dev) for name in candidate_models()}
    cv = {name: score(y, p) for name, (p, y) in oof.items()}
    best = min(cv, key=lambda n: cv[n]["log_loss"])
    print_table("Classifiers on selected features (rolling CV, raw probabilities)", cv)
    print(f"\nSelected: {best} using {features}")

    # 3-4. calibrate, then evaluate once on the holdout
    model = WinProbabilityModel(candidate_models()[best], features, best).fit(dev, dev["y"])
    model.calibrate(*oof[best])
    p_test = model.predict_proba(test)
    holdout = {**baselines(dev, test), "model": score(test["y"], p_test)}
    print_table(f"Holdout {TEST_SEASONS} (calibration scale {model.scale:.2f})", holdout)

    importance = permutation_importance(model, test, test["y"])
    calibration = plot_calibration(test["y"], p_test, CALIBRATION_PLOT)
    print("\nFeature importance on holdout (log-loss increase when shuffled):")
    for feature, value in importance.items():
        print(f"  {feature:16s} {value:+.4f}")

    # 5. production model: same settings, trained on every season
    final = WinProbabilityModel(candidate_models()[best], features, best).fit(table, table["y"])
    final.scale = model.scale
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(final, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps({
        "model": best,
        "features": features,
        "trained_through_season": int(table["season"].max()),
        "calibration_scale": model.scale,
        "cv_seasons": [CV_SEASONS[0], CV_SEASONS[-1]],
        "test_seasons": TEST_SEASONS,
        "cv": cv,
        "holdout": holdout,
        "feature_importance": importance,
        "calibration_curve": calibration,
    }, indent=2))
    print(f"\nSaved {MODEL_PATH.name}, {METRICS_PATH.name}, {CALIBRATION_PLOT.name} to {MODELS_DIR}")


if __name__ == "__main__":
    main()
