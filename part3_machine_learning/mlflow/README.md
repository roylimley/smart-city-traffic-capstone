# MLflow experiment tracking

`src/tracking.py` logs every model run (parameters, metrics, tags, model
version, and the model file when MLflow is installed) to the experiment
**smart-city-traffic**.

| File | When it is written |
|---|---|
| `mlruns/` | When `mlflow` is installed: a full MLflow file store. View it with `mlflow ui --backend-store-uri part3_machine_learning/mlflow/mlruns` and open http://127.0.0.1:5000 |
| `fallback_runs.json` | Always: the same run records as plain JSON (run id, parameters, metrics, tags, artifacts). If MLflow is missing, this is the only record and a WARNING is logged |

The committed `fallback_runs.json` comes from the run that produced the
results in this repository (7 runs: 3 classifiers, 4 regressors). To create
the MLflow store:

```bash
pip install mlflow
python part3_machine_learning/run_all.py --steps train deep
git add part3_machine_learning/mlflow/mlruns && git commit -m "Add MLflow run logs"
```

Model versions and the production/archived stage of each are recorded in
`../models/model_registry.json`. When MLflow is available, models are also
registered as `traffic_volume_regressor` and `traffic_risk_classifier`.
