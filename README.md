# IPL Match Outcome Predictor

A machine learning system that predicts the winner of an Indian Premier League (IPL) match before it begins, using historical match data from 2008 to 2024.

---

## What it does

Given pre-match information — two teams, venue, city, toss winner, and toss decision — the system:

- Computes team form, head-to-head records, and venue statistics from 17 seasons of historical data
- Predicts which team will win and returns a calibrated win probability
- Serves predictions through a REST API and an interactive web dashboard

---

## Dataset

**Source:** Kaggle IPL Dataset (2008–2024)

| File             | Description                                          | Size           |
| ---------------- | ---------------------------------------------------- | -------------- |
| `matches.csv`    | One row per match — teams, venue, toss, result       | 1,090 matches  |
| `deliveries.csv` | One row per ball — batsman, bowler, runs, dismissals | ~260,000 balls |

---

## How predictions are made

Every feature is computed using only historical matches played **before** the target match — no data leakage.

| Feature             | Description                                             |
| ------------------- | ------------------------------------------------------- |
| Rolling form        | Each team's win rate over their last 5 matches          |
| Cumulative win rate | Career win percentage up to that point                  |
| Venue win rate      | Each team's prior record at the specific ground         |
| Head-to-head rate   | Team 1's historical win rate against Team 2             |
| Toss features       | Who won the toss and whether they chose to bat or field |
| Difference features | Form diff, win rate diff, venue diff between both teams |

Three models are trained and compared — Logistic Regression, Random Forest, and XGBoost — using time-series cross-validation. The best model is saved and used for all predictions.

---

## Project structure

```
IPL Match Outcome Predictor/
├── matches.csv
├── deliveries.csv
├── src/
│   ├── config.py                   # constants, team name map, paths
│   ├── data/
│   │   └── load.py                 # load and clean raw CSVs
│   ├── features/
│   │   └── build_features.py       # leakage-safe feature engineering
│   └── models/
│       └── train.py                # train LR / RF / XGBoost, save best model
├── api/
│   └── main.py                     # FastAPI prediction endpoint
├── app/
│   └── streamlit_app.py            # interactive web dashboard
├── notebooks/
│   └── 01_eda.ipynb                # exploratory data analysis
├── models/                         # saved model.pkl, leaderboard.csv
├── requirements.txt
└── README.md
```

---

## Quickstart

### Install dependencies

```bash
pip install -r requirements.txt
```

### Train the model

```bash
python -m src.models.train
```

### Run the web dashboard

```bash
streamlit run app/streamlit_app.py
```

### Run the API

```bash
uvicorn api.main:app --reload --port 8000
```

Interactive API docs available at `http://localhost:8000/docs`

---

## Example API call

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "team1": "Mumbai Indians",
    "team2": "Chennai Super Kings",
    "venue": "Wankhede Stadium",
    "city": "Mumbai",
    "toss_winner": "Mumbai Indians",
    "toss_decision": "field"
  }'
```

**Response:**

```json
{
  "predicted_winner": "Chennai Super Kings",
  "win_probability": 0.513,
  "team1_win_probability": 0.487,
  "team2_win_probability": 0.513,
  "features": { "..." : "..." }
}
```

---

## Tech stack

| Layer               | Tools                                              |
| ------------------- | -------------------------------------------------- |
| Data & EDA          | Pandas, NumPy, Matplotlib, Seaborn, Jupyter        |
| Feature engineering | Pandas (rolling / groupby), Scikit-learn Pipelines |
| Modelling           | Scikit-learn, XGBoost, MLflow                      |
| API                 | FastAPI, Pydantic, Uvicorn                         |
| Frontend            | Streamlit, Plotly                                  |

---

## Model performance

Holdout: seasons 2023 and 2024 (144 matches). Training uses all prior seasons with `TimeSeriesSplit` cross-validation.

| Model               | Test Accuracy | F1   | AUC  |
| ------------------- | ------------- | ---- | ---- |
| Logistic Regression | 0.57          | 0.54 | 0.59 |
| Random Forest       | 0.52          | 0.43 | 0.61 |
| XGBoost             | 0.52          | 0.48 | 0.57 |

Cricket has high inherent randomness — pitch, weather, and individual performances cannot be captured from pre-match data alone. A realistic accuracy ceiling for pre-match prediction is around 68–75%.

---

## Disclaimer

Predictions are informed estimates based on historical patterns, not guarantees. This project is for educational and research purposes only.
