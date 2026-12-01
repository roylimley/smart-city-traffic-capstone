# Smart City Traffic Intelligence: From Data Analytics to AI-Powered Mobility

AI, ML and Data Science capstone project. An end-to-end traffic intelligence
solution for westbound I-94 (Minneapolis–St Paul), built on 48,204 hourly
records (Oct 2012 – Sep 2018) of traffic volume, weather and holidays.

| Part | What it delivers | Start here |
|---|---|---|
| **1 – Data analytics** | SQLite analysis, statistics, probability, Power BI dashboard kit, insights report | [`part1_data_analytics/`](part1_data_analytics/README.md) |
| **2 – Python** | Logged, reproducible cleaning and feature pipeline, 6 figures, CLI app | [`part2_python/`](part2_python/README.md) |
| **3 – Machine learning** | Classifiers and regressors, k-means, association rules, neural network + SHAP, MLflow, anomaly detection, recommender, Flask API, monitoring, responsible-AI report | [`part3_machine_learning/`](part3_machine_learning/README.md) |
| **Final report** | Methodology and findings across every task | [`final_capstone_report.pdf`](final_capstone_report.pdf) |

> **Accident data:** no real accident dataset was sourced. Part 3 uses a
> **documented proxy** risk label (high congestion + severe or low-visibility
> weather). See `part3_machine_learning/README.md`.

## Repository structure

```
smart-city-traffic-capstone/
├── data/
│   ├── raw/Metro_Interstate_Traffic_Volume.csv     # original data (unchanged)
│   └── processed/                                  # written by part2_python/pipeline.py
├── part1_data_analytics/
│   ├── sql/          queries.sql, run_sql_analysis.py, traffic.db, results/
│   ├── statistics/   stats_probability.py, results.md/json
│   ├── powerbi/      power_query.m, dax_measures.dax, build guide, expected results, previews
│   └── insights_report.pdf
├── part2_python/
│   ├── pipeline.py  feature_engineering.py  visualizations.py
│   ├── cli_app/traffic_cli.py   figures/   pipeline.log   logs/
│   └── report.pdf  README.md
├── part3_machine_learning/
│   ├── run_all.py  src/  notebooks/  models/  mlflow/
│   ├── deployment/  recommendation_system/  monitoring/
│   ├── figures/  results/  logs/
│   └── responsible_ai_report.pdf  README.md
├── tools/build_reports.sh        # Markdown -> PDF for all reports
├── final_capstone_report.pdf
└── requirements.txt
```

## Tools and technologies

Python 3.10+ (pandas, NumPy, Matplotlib, scikit-learn, SciPy, joblib, Flask),
SQLite, Power BI Desktop (Power Query/M, DAX), MLflow, SHAP, Git/GitHub.

## Reproduce everything

```bash
git clone https://github.com/<your-username>/smart-city-traffic-capstone.git
cd smart-city-traffic-capstone
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Part 1
python part1_data_analytics/sql/run_sql_analysis.py
python part1_data_analytics/statistics/stats_probability.py
python part1_data_analytics/powerbi/dashboard_answers.py

# Part 2
python part2_python/pipeline.py                      # add --debug for DEBUG output
python part2_python/cli_app/traffic_cli.py recommend --day-type Weekday --start 6 --end 20

# Part 3
python part3_machine_learning/run_all.py
python part3_machine_learning/deployment/test_api.py
python part3_machine_learning/deployment/app.py      # API on http://127.0.0.1:5000
mlflow ui --backend-store-uri part3_machine_learning/mlflow/mlruns
```

Each step takes seconds to about a minute on a laptop. No GPU is needed.

## Logging

Every module uses `logging.getLogger(__name__)`. Handlers are configured only
in the entry points:

| Entry point | Log file |
|---|---|
| `part2_python/pipeline.py` | console + `part2_python/pipeline.log` |
| `part2_python/cli_app/traffic_cli.py` | `part2_python/cli_app/cli_app.log` (problems also shown on screen) |
| `part3_machine_learning/run_all.py` | console + `part3_machine_learning/logs/part3.log` |

Format: `timestamp | LEVEL | module | message`. DEBUG is used for
intermediate values (shown with `--debug`), INFO for milestones, WARNING for
data changes and alerts, and ERROR for failures. The full table is in
`part2_python/README.md`.

## Key assumptions and limitations

- One sensor in one direction, with coverage gaps (Aug 2014 – Jun 2015), so
  year totals are not comparable without adjusting for coverage.
- When an hour has several weather records, the most severe weather is kept.
  Impossible values (0 K, 9,831 mm rain) are imputed with the median of the
  same calendar month.
- Data is split by time (train ≤ 2016, test 2017, monitor 2018). Results
  reflect patterns up to 2018.
- The risk classifier uses a proxy label and does not predict real
  accidents.
- The Power BI `.pbix` file must be built in Power BI Desktop (Windows)
  following `part1_data_analytics/powerbi/README.md`.
