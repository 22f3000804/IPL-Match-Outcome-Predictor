#  IPL Match Outcome Predictor

**A complete machine-learning project, from raw data to a deployed service, that estimates
who will win an Indian Premier League match once the toss is done and explains why.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-189FDD)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![pytest](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)



---

## Overview

Given two teams, the venue and the toss result, the system returns:

- **A calibrated win probability for each team.** When it says 55%, that side has won about 55% of the time.
- **A plain-language explanation.** It shows which factors moved the probability and by how many
  percentage points, plus match facts such as head-to-head, venue record and recent form.

It is served two ways: a **FastAPI REST API** (about 9 ms median per request) and an interactive
**Streamlit dashboard**. Both use the same prediction code.

## Highlights

- **No look-ahead leakage.** Features come from replaying 1,090 matches (2008–2024) in date
  order, and each match's features are read before its result is recorded. A unit test checks this.
- **Consistent probabilities by design.** P(A beats B) = 1 − P(B beats A) exactly, for any
  classifier. The model is trained on both team orders and averages the two at prediction time.
- **Honest model evaluation:**
  - Rolling season-by-season cross-validation (2013–2022).
  - Feature selection by cross-validated log-loss.
  - A comparison of three model families: logistic regression, random forest and XGBoost.
  - A single final check on seasons never seen during development (2023–2024).
- **Calibrated probabilities.** Platt scaling is fitted on out-of-fold predictions and checked
  with a calibration curve on the holdout seasons.
- **A conclusion backed by data.** The project shows that most popular cricket signals (toss,
  form, venue, head-to-head) carry no measurable predictive value at this data size. It reports
  this instead of overfitting to them.
- **Production habits:**
  - Input validation and messy-name handling (renamed franchises, 58 venue spellings merged into 36 grounds).
  - Pinned dependencies, with serving and training requirements kept separate.
  - Docker Compose.
  - 13 automated tests covering leakage, symmetry, the API, latency and the dashboard.

## Dashboard

Pick the teams, venue and toss. The dashboard shows each side's probability, the factors behind
it, and a "How good is the model?" panel with holdout metrics and this calibration curve:

<p align="center">
  <img src="models/calibration.png" alt="Calibration curve on the 2023–2024 holdout" width="380">
</p>

## Architecture

```mermaid
flowchart LR
    A[matches.csv<br/>2008–2024] --> B[data.py<br/>clean names,<br/>derive batting order]
    B --> C[features.py<br/>leakage-safe<br/>running history]
    C --> D[train.py<br/>rolling CV, feature &<br/>model selection, calibration]
    D --> E[(models/<br/>model.pkl<br/>metrics.json)]
    E --> F[predictor.py<br/>prediction + explanation]
    C --> F
    F --> G[FastAPI<br/>/predict]
    F --> H[Streamlit<br/>dashboard]
```

| Stage | Module | What it does |
|---|---|---|
| Clean | [src/data.py](src/data.py) | Drops no-result matches, merges renamed franchises and venue spellings, derives who batted first |
| Features | [src/features.py](src/features.py) | Running win/loss records, read before each result is added. The same code serves live requests |
| Model | [src/model.py](src/model.py) | Symmetric training and prediction, with Platt calibration that keeps the symmetry |
| Train | [src/train.py](src/train.py) | Cross-validation, feature selection, model comparison, holdout scoring, saves the model |
| Serve | [src/predictor.py](src/predictor.py) | Shared by [api/main.py](api/main.py) and [app/streamlit_app.py](app/streamlit_app.py) |

## Methodology

**Candidate features**, all from team 1's point of view:
- recent form (last 5 matches)
- win rate this season
- all-time win rate
- win rate at the venue
- head-to-head record
- toss
- how often the chasing side wins at the ground
- IPL experience

Small samples are pulled toward 50%, so new teams and new grounds don't get extreme values.

**Feature selection.** A feature is kept only if it lowers cross-validated log-loss. Only the
**all-time win-rate difference** passes. The other features are still shown to users as context,
labelled as not affecting the probability. Selection re-runs at every retrain, so a feature that
becomes predictive later is picked up automatically.

**Model selection.** Logistic regression beat random forest and XGBoost on cross-validated log-loss.

## Results

Holdout: the 2023–2024 seasons, 144 matches never seen during development.

| | Accuracy | Macro F1 | ROC-AUC | Brier ↓ | Log-loss ↓ |
|---|---|---|---|---|---|
| Majority-class baseline | 0.521 | 0.342 | 0.500 | 0.250 | 0.693 |
| "Better win rate wins" baseline | 0.569 | 0.569 | 0.552 | 0.252 | 0.698 |
| **Model** | **0.569** | **0.569** | **0.552** | **0.249** | **0.690** |

**Key finding:** before a ball is bowled, T20 cricket is close to a coin flip. The model's
probabilities are well calibrated and its latency target is met. However, no feature that can be
built from team-level match history ranks winners much better than chance in recent seasons. An
Elo rating was also tested and did not help either. Better accuracy would need new kinds of data:
playing XIs and player ratings, pitch and weather reports, or squad strength.

Full metrics: [models/metrics.json](models/metrics.json).

## Quickstart

```bash
python -m venv .venv
.venv\Scripts\activate                 # macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt

streamlit run app/streamlit_app.py     # dashboard -> http://localhost:8501
uvicorn api.main:app --port 8000       # API       -> http://localhost:8000/docs
python -m src.train                    # retrain (about 15 s) -> models/
pytest                                 # run the tests
```



Requirements files:
- `requirements.txt`: serving only.
- `requirements-train.txt`: adds what retraining needs.
- `requirements-dev.txt`: adds testing and notebook tools.

## API

`POST /predict`

```json
{
  "team1": "Mumbai Indians",
  "team2": "Chennai Super Kings",
  "venue": "Wankhede Stadium",
  "toss_winner": "Mumbai Indians",
  "toss_decision": "field"
}
```

Response (shortened):

```json
{
  "team1_win_probability": 0.489,
  "team2_win_probability": 0.511,
  "favourite": null,
  "factors": [
    {"name": "All-time record",
     "detail": "Mumbai Indians 144-117 (55%), Chennai Super Kings 138-99 (58%)",
     "favours": "Chennai Super Kings", "used_by_model": true, "impact_points": 1.1},
    {"name": "Head-to-head",
     "detail": "Mumbai Indians 20-17 against Chennai Super Kings",
     "favours": "Mumbai Indians", "used_by_model": false, "impact_points": null}
  ],
  "disclaimer": "..."
}
```

- `favourite` is `null` when the match is within 2 points of 50/50.
- Invalid input returns `400` or `422` with a clear message.
- Old names such as "Kings XI Punjab" are cleaned automatically.
- `GET /options` lists the valid teams and venues.
- `GET /health` is a liveness check.

## Testing

| Test | What it guarantees |
|---|---|
| Future leakage | Changing every 2024 result leaves all earlier features unchanged |
| Symmetry | P(A beats B) + P(B beats A) = 1, even for a tree model (XGBoost) |
| Name cleaning | Renamed franchises and venue spellings map to one canonical name |
| API | Valid responses, complementary probabilities, bad requests rejected |
| Latency | 95th-percentile request time under 200 ms |
| Dashboard | Renders a prediction and updates when inputs change |

## Project structure

```
├── matches.csv              Kaggle IPL dataset, 2008–2024
├── src/
│   ├── config.py            paths, name maps, settings
│   ├── data.py              loading and cleaning
│   ├── features.py          leakage-safe feature engine
│   ├── model.py             symmetric, calibrated model
│   ├── train.py             training and evaluation pipeline
│   └── predictor.py         prediction + explanations
├── api/main.py              FastAPI service
├── app/streamlit_app.py     Streamlit dashboard
├── models/                  model.pkl, metrics.json, calibration.png
├── notebooks/01_eda.ipynb   exploratory data analysis
├── tests/                   pytest suite
├── Dockerfile, docker-compose.yml
└── requirements*.txt
```

## Retraining

Once before each season, append the finished season to `matches.csv`, run `python -m src.train`
and commit `models/`. During a season, new results can be appended without retraining. The API
picks them up on restart, which refreshes the form, venue and head-to-head context.

## Future work

- **Player-level inputs:** playing XIs, player ratings and auction or squad strength, the most likely route to higher accuracy.
- **Live, ball-by-ball probability** as a separate `/predict/live` endpoint.
- **Pitch, weather and day/night conditions**, which are not in the current dataset.
