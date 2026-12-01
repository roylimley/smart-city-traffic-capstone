# Part 3 – Machine Learning and AI: Intelligent Mobility Solution

> **Accident data:** no real accident dataset was sourced. The classification
> task uses a **documented proxy label** (`high_risk`), defined below. Its
> predictions are **not** predictions of real accidents.

## Structure

```
part3_machine_learning/
├── run_all.py                  # ENTRY POINT: runs every step, configures logging
├── src/
│   ├── common.py               # paths, feature set, proxy label, time-based split
│   ├── tracking.py             # MLflow tracking (JSON fallback if MLflow is missing)
│   ├── train_models.py         # Task 1 + 6.1/6.2: classifiers, regressors, model registry
│   ├── unsupervised.py         # Task 2: k-means clusters + Apriori association rules
│   ├── deep_learning.py        # Task 3: neural network + SHAP explainability
│   ├── anomaly_detection.py    # Task 4 (extra): self-supervised autoencoder anomaly detector
│   ├── feature_builder.py      # builds model inputs from date/hour/weather (API + recommender)
│   └── fairness.py             # Task 7: error by day type, time, weather, season
├── recommendation_system/recommender.py   # Task 5 (also a CLI)
├── deployment/app.py, test_api.py         # Task 6.3 Flask API + smoke test, sample responses
├── monitoring/monitor.py, monitoring_dashboard.html   # Tasks 6.4–6.5 drift checks + PASS/ALERT
├── models/                     # joblib models + model_registry.json (versions and stages)
├── mlflow/                     # experiment tracking records (see mlflow/README.md)
├── notebooks/part3_walkthrough.ipynb
├── figures/  results/  logs/part3.log
└── responsible_ai_report.md / .pdf      # bias, fairness, governance, sustainability
```

## How to run

```bash
# from the repository root (Part 2 must have produced data/processed/traffic_features.csv)
pip install -r requirements.txt
python part3_machine_learning/run_all.py                      # all steps, about 30 s on a laptop
python part3_machine_learning/run_all.py --steps train deep   # selected steps
python part3_machine_learning/deployment/test_api.py          # API smoke test (no server needed)
python part3_machine_learning/deployment/app.py               # start the API on http://127.0.0.1:5000
python part3_machine_learning/recommendation_system/recommender.py --date 2018-10-03 --earliest 6 --latest 20
mlflow ui --backend-store-uri part3_machine_learning/mlflow/mlruns   # after a run with mlflow installed
```

Example API call:

```bash
curl -X POST http://127.0.0.1:5000/predict/volume -H "Content-Type: application/json" \
     -d '{"datetime": "2018-10-03 17:00", "weather": "Rain", "temp_c": 9}'
```

## Proxy accident-risk label

```python
q1, q2, q3 = df["traffic_volume"].quantile([0.25, 0.5, 0.75])        # congestion_category (Part 2)
SEVERE_WEATHER = ["Thunderstorm", "Squall", "Snow"]
is_low_visibility = weather_main in {Mist, Fog, Haze, Smoke}          # or any such tag in that hour
high_risk = congestion_category in {High, Severe} AND (weather_main in SEVERE_WEATHER OR is_low_visibility)
```

About 9.7% of hours are labelled high-risk.

## Models and results (test year 2017; trained on Oct 2012 – Dec 2016)

All models share 32 features: time features, cyclical hour/day/month
encodings, a holiday flag, weather one-hot encodings and weather indicators.

| Task | Version | Algorithm | Key metrics | Stage |
|---|---|---|---|---|
| Classification (proxy risk) | v1 | Logistic regression (baseline) | F1 0.816, ROC AUC 0.991 | archived |
| | v2 | Random forest | F1 0.951, ROC AUC 0.999 | archived |
| | v3 | Hist. gradient boosting | **F1 0.961**, ROC AUC 0.999, precision 0.956, recall 0.967 | **production** |
| Regression (volume) | v1 | Linear regression (baseline) | MAE 798, R² 0.733 | archived |
| | v2 | Random forest | MAE 238, R² 0.964 | archived |
| | v3 | Hist. gradient boosting | **MAE 238, R² 0.965** | **production** |
| | v4 | Neural network (MLP 128-64-32) | MAE 259, R² 0.959 | candidate |

Full details are in `models/model_registry.json`, `results/*.csv` and `mlflow/`.

## Logging

`run_all.py` configures a console handler and `logs/part3.log`. Each module
uses `logging.getLogger(__name__)`. INFO is used for milestones and saved
models and figures. WARNING is used for monitoring alerts, anomaly flags and
missing optional libraries. ERROR (with `exc_info`) is used when a run cannot
continue. `print()` is used only for the answers shown by the recommender CLI.

## Optional libraries

`mlflow`, `shap` and `mlxtend` are listed in `requirements.txt`. If any of
them is missing, the code still runs:

- **mlflow:** runs are recorded in `mlflow/fallback_runs.json`.
- **shap:** SHAP values are estimated by permutation sampling, which gives the
  same Shapley values.
- **mlxtend:** a built-in Apriori implementation is used.

The results in this repository were produced **without** those three
packages, so the MLflow store has to be created locally (see
`mlflow/README.md`).
