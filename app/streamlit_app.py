"""Streamlit dashboard for pre-match IPL win probabilities.

    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run from any folder

import streamlit as st  # noqa: E402

from src.config import CALIBRATION_PLOT, DISCLAIMER, METRICS_PATH  # noqa: E402
from src.predictor import Predictor  # noqa: E402

st.set_page_config(page_title="IPL Win Probability", page_icon="🏏", layout="centered")


@st.cache_resource
def get_predictor() -> Predictor:
    return Predictor()


predictor = get_predictor()

st.title("🏏 IPL Win Probability")
st.caption("Pre-match estimate, made at the toss, from 17 seasons of IPL results.")

# -- inputs --------------------------------------------------------------------
col1, col2 = st.columns(2)
team1 = col1.selectbox("Team 1", predictor.teams, index=predictor.teams.index("Mumbai Indians"))
team2 = col2.selectbox("Team 2", [t for t in predictor.teams if t != team1])
venue = st.selectbox("Venue", predictor.venues, index=predictor.venues.index("Wankhede Stadium"))
col1, col2, col3 = st.columns([2, 1, 1])
toss_winner = col1.radio("Toss won by", [team1, team2], horizontal=True)
toss_decision = col2.radio("Chose to", ["bat", "field"], horizontal=True)
is_playoff = col3.toggle("Playoff")

# -- prediction ----------------------------------------------------------------
result = predictor.predict(team1, team2, venue, toss_winner, toss_decision, is_playoff)
p1, p2 = result["team1_win_probability"], result["team2_win_probability"]

st.divider()
if result["favourite"]:
    st.subheader(f"{result['favourite']} slightly favoured" if max(p1, p2) < 0.6
                 else f"{result['favourite']} favoured")
else:
    st.subheader("Too close to call")
col1, col2 = st.columns(2)
col1.metric(team1, f"{p1:.0%}")
col2.metric(team2, f"{p2:.0%}")
st.progress(p1, text=f"{team1} ◀ ▶ {team2}")

st.markdown("#### Why")
for f in result["factors"]:
    if f["used_by_model"]:
        lean = f" — **+{f['impact_points']:.1f} pts {f['favours']}**" if f["favours"] else ""
        st.markdown(f"- **{f['name']}:** {f['detail']}{lean}")

with st.expander("Other match facts (shown for context — no proven effect on results)"):
    for f in result["factors"]:
        if not f["used_by_model"]:
            st.markdown(f"- **{f['name']}:** {f['detail']}")

st.info(DISCLAIMER, icon="ℹ️")

# -- model card ----------------------------------------------------------------
if METRICS_PATH.exists():
    with st.expander("How good is the model?"):
        m = json.loads(METRICS_PATH.read_text())
        st.write(f"Tested on the {m['test_seasons'][0]}–{m['test_seasons'][-1]} seasons, "
                 f"which the model never saw while being built:")
        st.table({name.replace("_", " "): {k: round(v, 3) for k, v in row.items()}
                  for name, row in m["holdout"].items()})
        if CALIBRATION_PLOT.exists():
            st.image(str(CALIBRATION_PLOT), caption="Do predicted probabilities match reality?",
                     width=380)
