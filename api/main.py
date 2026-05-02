"""FastAPI prediction service.

Run:
    uvicorn api.main:app --reload --port 8000

POST /predict with PredictRequest body. Returns predicted winner + probability.
The endpoint computes leakage-safe pre-match features on the fly using the
historical CSVs, then runs the saved sklearn pipeline.
"""
from __future__ import annotations
from datetime import date as Date
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import MODELS_DIR, KNOWN_TEAMS
from src.data.load import load_matches
from src.features.build_features import (
    build_feature_table, FEATURE_COLUMNS, CATEGORICAL_COLUMNS,
)


app = FastAPI(title="IPL Match Outcome Predictor", version="0.1.0")


@lru_cache(maxsize=1)
def _model():
    p = MODELS_DIR / "model.pkl"
    if not p.exists():
        raise RuntimeError("model.pkl not found — run `python -m src.models.train` first.")
    return joblib.load(p)


@lru_cache(maxsize=1)
def _history():
    return load_matches()


class PredictRequest(BaseModel):
    team1: str = Field(..., description="Home / first team")
    team2: str = Field(..., description="Away / second team")
    venue: str
    city: str | None = None
    toss_winner: str
    toss_decision: str = Field(..., pattern="^(bat|field)$")
    match_date: Date | None = None  # defaults to "today" -> uses all known history


class PredictResponse(BaseModel):
    predicted_winner: str
    win_probability: float
    team1_win_probability: float
    team2_win_probability: float
    features: dict


def _build_single_match_features(req: PredictRequest) -> pd.DataFrame:
    hist = _history()
    match_date = pd.Timestamp(req.match_date) if req.match_date else hist["date"].max() + pd.Timedelta(days=1)
    synthetic = pd.DataFrame([{
        "id": -1,
        "season": str(match_date.year),
        "city": req.city,
        "date": match_date,
        "match_type": "League",
        "venue": req.venue,
        "team1": req.team1,
        "team2": req.team2,
        "toss_winner": req.toss_winner,
        "toss_decision": req.toss_decision,
        "winner": req.team1,  # placeholder; not used for prediction
    }])
    combined = pd.concat([hist, synthetic], ignore_index=True, sort=False)
    feats = build_feature_table(combined)
    row = feats[feats["id"] == -1]
    if row.empty:
        raise HTTPException(500, "Feature row missing")
    return row


@app.get("/health")
def health():
    return {"status": "ok", "teams": KNOWN_TEAMS}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if req.team1 == req.team2:
        raise HTTPException(400, "team1 and team2 must differ")
    if req.toss_winner not in (req.team1, req.team2):
        raise HTTPException(400, "toss_winner must be team1 or team2")
    row = _build_single_match_features(req)
    X = row[FEATURE_COLUMNS + CATEGORICAL_COLUMNS]
    proba = float(_model().predict_proba(X)[0, 1])
    winner = req.team1 if proba >= 0.5 else req.team2
    return PredictResponse(
        predicted_winner=winner,
        win_probability=max(proba, 1 - proba),
        team1_win_probability=proba,
        team2_win_probability=1 - proba,
        features={c: (None if pd.isna(row.iloc[0][c]) else float(row.iloc[0][c]))
                   for c in FEATURE_COLUMNS},
    )
