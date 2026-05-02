Project statement — Machine Learning / Data Science

IPL Match Outcome Predictor

An end-to-end machine learning system that predicts the winner of an Indian Premier League match before it begins, given pre-match conditions — and mid-match, given live game state.

Duration: 7 weeks
Level: Intermediate
Domain: ML + Data Engineering
Dataset: Kaggle IPL 2008–2024
1. Background and motivation

The Indian Premier League is one of the most data-rich sporting competitions in the world, with over 1,000 matches of historical data spanning 17 seasons. Despite this wealth of information, match prediction remains an open and challenging problem — cricket is an inherently dynamic sport where context matters enormously: the same two teams can produce wildly different results depending on venue, pitch conditions, recent form, and toss decisions.

Existing prediction models either rely on oversimplified heuristics (team rankings, head-to-head win percentage) or black-box deep learning models that offer no explainability. This project builds a transparent, feature-rich prediction system that any cricket fan can interrogate and understand — and that any interviewer or hackathon judge can be impressed by.

2. Problem statement

Given structured pre-match information about two IPL teams — including their historical head-to-head record, recent form, venue statistics, toss outcome, and player availability — build a binary classification model that predicts which team will win the match, along with a calibrated win probability.

Formally: given an input feature vector X = {team1, team2, venue, toss_winner, toss_decision, season, recent_form_t1, recent_form_t2, h2h_win_rate, ...}, learn a function f(X) → P(team1 wins) ∈ [0, 1].

3. Objectives

Collect, clean, and explore IPL match data from 2008–2024 using Python and Pandas
Engineer at least 10 meaningful features from raw match and delivery data, including rolling form windows and head-to-head statistics
Train and compare at least three classification models — Logistic Regression, Random Forest, and XGBoost — using proper time-series cross-validation
Achieve prediction accuracy of 68–75% on held-out test matches (accounting for cricket's inherent randomness)
Build and deploy a REST API endpoint that accepts pre-match inputs and returns a prediction with confidence score
Deliver a live interactive Streamlit web app that any user can operate without technical knowledge
Document the entire pipeline in a GitHub repository with a professional README, EDA notebook, and model card
4. Scope

In scope

Pre-match outcome prediction (binary win/loss) · Rolling team form features · Head-to-head statistics · Venue and toss analysis · XGBoost / Random Forest models · FastAPI prediction endpoint · Streamlit dashboard · MLflow experiment tracking · Dockerised deployment

Out of scope

Player injury prediction · Real-time ball-by-ball data ingestion · Score prediction (regression) · Auction value estimation · Fantasy cricket recommendations · Financial betting integrations · Mobile app development

What to add for hackathons ↗
5. Dataset

The primary source is the Kaggle IPL Dataset (2008–2024), consisting of two CSV files:

matches.csv — one row per match with teams, venue, toss, result, player of the match
deliveries.csv — one row per ball with batsman, bowler, runs, extras, dismissals
Supplementary data from CricAPI or Cricinfo can be used to extend coverage to the 2024 and 2025 seasons. Total dataset size after merging: approximately 1,050 matches and 250,000 ball-by-ball delivery records.

1,050+

Matches (2008–2024)

17

IPL seasons

~250K

Ball-by-ball records

10+

Engineered features

6. Feature engineering plan

Raw match data is insufficient for accurate prediction. The following features must be derived from historical records, always computed only from matches played before the target match to avoid data leakage:

Rolling form: each team's win rate over their last 5 matches as of the match date
Head-to-head rate: team1's historical win rate against team2 specifically
Venue advantage: each team's win rate at the specific ground
Toss advantage: binary flag for toss winner + decision (bat/field)
Chase advantage at venue: historical win rate for teams batting second at this ground
Season phase: group stage vs knockout (pressure increases win probability variance)
Day/night flag: evening matches have stronger dew effect, influencing chase success
Overall win rate: each team's cumulative win percentage across all historical matches
Get feature engineering code ↗
7. Technical challenges

Data leakage

Rolling features must be computed using only pre-match data. Using sklearn's standard train-test split on this dataset will leak future information into training features, inflating accuracy by 10–15%.

Class imbalance

Team2 (away) wins slightly less often in some seasons. Must evaluate with F1-score and precision-recall, not just accuracy, and use stratified sampling.

Sparse features

New teams (GT, LSG) have limited historical data. Head-to-head rates for new matchups may be based on fewer than 5 games, making them unreliable signals.

Cricket's randomness

Any single IPL match has genuine randomness from weather, pitch conditions, and individual performances. A ceiling of ~75% accuracy is realistic and must be communicated clearly.

8. Tech stack

Layer	Tools
Data & EDA	PandasNumPyMatplotlibSeabornJupyter
Feature eng.	Pandas (rolling/groupby)Scikit-learn Pipelines
Modelling	Scikit-learnXGBoostLightGBMOptunaMLflow
API backend	FastAPIPydanticUvicornJoblib
Frontend	StreamlitPlotly
Deployment	DockerStreamlit CloudRenderGitHub Actions
9. Deliverables

01
EDA Jupyter notebook — exploratory analysis with charts for toss impact, venue win rates, team form, head-to-head matrix, and season trends
02
Feature engineering script — reproducible Python module that generates the full feature matrix from raw CSVs with zero leakage
03
Trained model — XGBoost classifier serialised as a .pkl file, with MLflow experiment logs comparing all candidate models
04
FastAPI service — REST endpoint accepting pre-match inputs, returning predicted winner and win probability, Dockerised
05
Streamlit web app — live interactive dashboard deployed on Streamlit Cloud where users can select teams, venue, and toss to get a prediction
06
GitHub repository — organised codebase with README, architecture diagram, dataset instructions, and model card documenting accuracy, limitations, and bias notes
10. Success criteria

Pre-match accuracy of 68–75% on a held-out test set of the last 2 IPL seasons
F1-score above 0.70 on both classes (avoid predicting the majority team in every match)
Feature importance chart that produces interpretable, cricket-sensible rankings
API latency under 200ms per prediction request on a free-tier cloud server
Streamlit app fully functional and publicly accessible via a shareable URL
Codebase documented well enough that another developer can reproduce the results from scratch