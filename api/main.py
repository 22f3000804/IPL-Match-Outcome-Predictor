"""REST API for pre-match IPL win probabilities.

    uvicorn api.main:app --port 8000        # docs at http://localhost:8000/docs

Pre-match only. A future live (ball-by-ball) model belongs on its own endpoint,
e.g. /predict/live, without touching this one.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import DISCLAIMER
from src.predictor import Predictor


@lru_cache(maxsize=1)
def get_predictor() -> Predictor:
    return Predictor()


@asynccontextmanager
async def lifespan(_: FastAPI):
    get_predictor()          # load model + history once, before the first request
    yield


app = FastAPI(title="IPL Match Outcome Predictor", version="1.0.0",
              description=DISCLAIMER, lifespan=lifespan)


class MatchRequest(BaseModel):
    team1: str = Field(examples=["Mumbai Indians"])
    team2: str = Field(examples=["Chennai Super Kings"])
    venue: str = Field(examples=["Wankhede Stadium"])
    toss_winner: str = Field(examples=["Mumbai Indians"])
    toss_decision: Literal["bat", "field"]
    is_playoff: bool = False


class Factor(BaseModel):
    name: str
    detail: str
    favours: str | None
    used_by_model: bool
    impact_points: float | None = Field(
        description="Percentage points this factor moves the probability (model factors only)")


class Prediction(BaseModel):
    team1: str
    team2: str
    team1_win_probability: float
    team2_win_probability: float
    favourite: str | None = Field(description="null when the match is too close to call")
    factors: list[Factor]
    model: str
    disclaimer: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/options")
def options():
    """Valid teams and known venues."""
    p = get_predictor()
    return {"teams": p.teams, "venues": p.venues}


@app.post("/predict", response_model=Prediction)
def predict(match: MatchRequest):
    try:
        return get_predictor().predict(**match.model_dump())
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err)) from err
