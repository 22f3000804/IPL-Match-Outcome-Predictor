# IPL Match Outcome Predictor

Pre-match win probability for Indian Premier League matches, made at the toss, with
a plain-language explanation of what drives it. Served as a REST API (~10 ms per
request) and a Streamlit dashboard.

> For fan engagement and content only — **not for betting or wagering.**
> Cricket is close to a coin flip before a ball is bowled; treat every number as an estimate.

---

## Quickstart

```bash
python -m venv .venv && .venv\Scripts\activate      # macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt

python -m src.train                    # retrain (≈15 s) -> models/
streamlit run app/streamlit_app.py     # dashboard  -> http://localhost:8501
uvicorn api.main:app --port 8000       # API        -> http://localhost:8000/docs
pytest                                 # tests
```

Or with Docker: `docker compose up` (dashboard on 8501, API on 8000).

---

## API

`POST /predict`

```json
{
  "team1": "Mumbai Indians",
  "team2": "Chennai Super Kings",
  "venue": "Wankhede Stadium",
  "toss_winner": "Mumbai Indians",
  "toss_decision": "field",
  "is_playoff": false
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
- `factors` lists what the model used (with its effect in percentage points) and
  other match facts shown as context only.
- Swapping `team1` and `team2` always gives the complementary probability.
- `GET /options` lists valid teams and known venues. Old names ("Kings XI Punjab",
  "Wankhede Stadium, Mumbai") are accepted and cleaned automatically.

---

## How it works

| Step | Where | What |
|---|---|---|
| Clean | [src/data.py](src/data.py) | Drops no-result matches, merges renamed franchises and the ~60 venue spellings into one name per ground, derives who batted first |
| Features | [src/features.py](src/features.py) | Replays matches in date order; each match's features are read **before** its result is added, so nothing leaks from the future. The same code serves live requests |
| Model | [src/model.py](src/model.py) | Trained on every match from both teams' sides and averaged at prediction time, so P(A beats B) = 1 − P(B beats A). Platt-scaled for calibrated probabilities |
| Train | [src/train.py](src/train.py) | Rolling season cross-validation (2013–2022), greedy feature selection, model selection, calibration, one final holdout check on 2023–2024 |
| Serve | [src/predictor.py](src/predictor.py) | Shared by [api/main.py](api/main.py) and [app/streamlit_app.py](app/streamlit_app.py) |

**Candidate features** (all from team1's point of view): recent form (last 5), win rate
this season, all-time win rate, win rate at the venue, head-to-head record, toss,
how often the chasing side wins at the ground combined with who is chasing, IPL experience,
and a playoff flag. Small samples (new teams, new grounds) are pulled toward 50%,
which keeps Gujarat Titans and Lucknow Super Giants from getting extreme values.

**Feature selection.** A feature is kept only if it lowers cross-validated log-loss. On
2008–2022 data only the **all-time win-rate difference** passes. Form, venue,
head-to-head, toss and chasing records add noise, not signal, at this sample size
(~1,000 matches), so they are shown to users as context but do not move the probability.
Selection re-runs at every retrain, so if one of them becomes predictive it is picked up.

**Models compared:** logistic regression, random forest, XGBoost. Logistic regression
wins on cross-validated log-loss.

---

## Results (holdout: 2023–2024, 144 matches, never seen during development)

| | Accuracy | Macro F1 | ROC-AUC | Brier ↓ | Log-loss ↓ |
|---|---|---|---|---|---|
| Majority class baseline | 0.521 | 0.342 | 0.500 | 0.250 | 0.693 |
| "Better win rate wins" baseline | 0.569 | 0.569 | 0.552 | 0.252 | 0.698 |
| **Model** | **0.569** | **0.569** | **0.552** | **0.249** | **0.690** |

The calibration curve ([models/calibration.png](models/calibration.png)) sits close
to the diagonal: when the model says 55%, that side wins about 55% of the time.
Full numbers: [models/metrics.json](models/metrics.json).

**Against the targets in the problem statement:** calibration and latency are met.
Accuracy (68–75%), ROC-AUC (0.72) and Brier score (< 0.21) are **not**, and are not
reachable with team-level match history alone. Since 2018 no feature in this
dataset (including an Elo rating, which was tested) ranks winners better than chance.
Reaching those numbers would need new inputs, such as playing XIs and player
ratings, pitch and weather reports, or auction and squad strength.

---

## Retraining

Once before each season: append the finished season to `matches.csv`, run
`python -m src.train`, and commit `models/`. During a season, new results can be
appended without retraining. The API reads them on restart, which updates form,
venue and head-to-head context.

## Not covered (this phase)

Live ball-by-ball probability (add it as a separate endpoint such as `/predict/live`),
player-level predictions, score prediction, team-sheet and injury changes, day/night
(not in the dataset), and predictions before the toss.

## Project layout

```
matches.csv               Kaggle IPL dataset, 2008–2024
src/                      config, data, features, model, train, predictor
api/main.py               FastAPI service
app/streamlit_app.py      dashboard
models/                   model.pkl, metrics.json, calibration.png
notebooks/01_eda.ipynb    exploratory analysis
tests/                    leakage, symmetry, API, latency and dashboard tests
```
