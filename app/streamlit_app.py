"""Streamlit dashboard for IPL match outcome prediction.

Run:
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations
import sys
from pathlib import Path

# allow running from repo root without installing as package
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd
import streamlit as st

from src.config import MODELS_DIR, KNOWN_TEAMS
from src.data.load import load_matches
from src.features.build_features import (
    build_feature_table, FEATURE_COLUMNS, CATEGORICAL_COLUMNS,
)


st.set_page_config(page_title="IPL Predictor", page_icon=":cricket_bat_and_ball:", layout="centered")


@st.cache_resource
def load_model():
    return joblib.load(MODELS_DIR / "model.pkl")


@st.cache_data
def load_history():
    return load_matches()


st.title("IPL Match Outcome Predictor")
st.caption("Pre-match win probability based on form, head-to-head, venue, and toss.")

hist = load_history()
model = load_model()

teams = sorted(set(hist["team1"]) | set(hist["team2"]) | set(KNOWN_TEAMS))
venues = sorted(hist["venue"].dropna().unique().tolist())
cities = sorted(hist["city"].dropna().unique().tolist())

col1, col2 = st.columns(2)
with col1:
    team1 = st.selectbox("Team 1", teams, index=teams.index("Mumbai Indians") if "Mumbai Indians" in teams else 0)
with col2:
    others = [t for t in teams if t != team1]
    team2 = st.selectbox("Team 2", others, index=0)

venue = st.selectbox("Venue", venues)
city = st.selectbox("City", cities)
toss_winner = st.radio("Toss winner", [team1, team2], horizontal=True)
toss_decision = st.radio("Toss decision", ["bat", "field"], horizontal=True)

if st.button("Predict", type="primary"):
    synthetic = pd.DataFrame([{
        "id": -1,
        "season": str(pd.Timestamp.today().year),
        "city": city,
        "date": hist["date"].max() + pd.Timedelta(days=1),
        "match_type": "League",
        "venue": venue,
        "team1": team1, "team2": team2,
        "toss_winner": toss_winner,
        "toss_decision": toss_decision,
        "winner": team1,
    }])
    combined = pd.concat([hist, synthetic], ignore_index=True, sort=False)
    feats = build_feature_table(combined)
    row = feats[feats["id"] == -1]
    X = row[FEATURE_COLUMNS + CATEGORICAL_COLUMNS]
    proba = float(model.predict_proba(X)[0, 1])
    winner = team1 if proba >= 0.5 else team2

    st.subheader(f"Predicted winner: {winner}")
    c1, c2 = st.columns(2)
    c1.metric(f"{team1} win prob", f"{proba*100:.1f}%")
    c2.metric(f"{team2} win prob", f"{(1-proba)*100:.1f}%")
    st.progress(proba)

    with st.expander("Feature snapshot"):
        st.dataframe(row[FEATURE_COLUMNS].T.rename(columns={row.index[0]: "value"}))

st.caption("Model: see models/leaderboard.csv. Disclaimer: cricket has high inherent randomness; "
           "treat probabilities as informed estimates, not certainties.")
