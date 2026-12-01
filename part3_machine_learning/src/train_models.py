"""Part 3, Task 1 – supervised models + Task 6.1/6.2 versioning and tracking.

Classification: proxy accident-risk label `high_risk`
    v1 Logistic Regression (baseline, class-balanced)
    v2 Random Forest (class-balanced)
    v3 HistGradientBoosting (class-balanced via sample weights)
Regression: hourly `traffic_volume`
    v1 Linear Regression (baseline)
    v2 Random Forest
    v3 HistGradientBoosting

All models use the same feature set (common.FEATURES) and a time-based split:
train Oct 2012-Dec 2016, test 2017. Every run is tracked (MLflow when available)
and every model is saved with a version entry in models/model_registry.json.
"""
from __future__ import annotations

import json
import logging
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error, precision_score,
                             r2_score, recall_score, roc_auc_score, root_mean_squared_error,
                             RocCurveDisplay)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from common import FEATURES, FIG_DIR, MODELS_DIR, RESULTS_DIR, FEATURES_CSV, file_hash, split
from tracking import Tracker

logger = logging.getLogger(__name__)
SEED = 42


def classification_models():
    return {
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED)),
        "random_forest": RandomForestClassifier(
            n_estimators=200, max_depth=12, min_samples_leaf=10, class_weight="balanced",
            n_jobs=-1, random_state=SEED),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.06, max_leaf_nodes=31, random_state=SEED),
    }


def regression_models():
    return {
        "linear_regression": make_pipeline(StandardScaler(), LinearRegression()),
        "random_forest": RandomForestRegressor(
            n_estimators=150, max_depth=16, min_samples_leaf=5, n_jobs=-1, random_state=SEED),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            max_iter=500, learning_rate=0.06, max_leaf_nodes=63, random_state=SEED),
    }


def _register(registry: list, task: str, version: int, name: str, path, metrics: dict,
              params: dict, data_hash: str) -> None:
    registry.append({
        "model_name": f"{task}_model", "version": f"v{version}", "algorithm": name,
        "file": str(path.relative_to(MODELS_DIR.parent)), "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "train_period": "2012-10-02 to 2016-12-31", "test_period": "2017",
        "features": len(FEATURES), "data_sha256_12": data_hash, "metrics": metrics, "params": params,
        "stage": "candidate",
    })


def train_classification(train, test, tracker, registry, data_hash):
    X_tr, y_tr, X_te, y_te = train[FEATURES], train["high_risk"], test[FEATURES], test["high_risk"]
    logger.info("Classification target high_risk: train positives %.1f%%, test positives %.1f%%",
                100 * y_tr.mean(), 100 * y_te.mean())
    rows, fitted = [], {}
    for version, (name, model) in enumerate(classification_models().items(), start=1):
        start = time.time()
        if name == "hist_gradient_boosting":
            model.fit(X_tr, y_tr, sample_weight=compute_sample_weight("balanced", y_tr))
        else:
            model.fit(X_tr, y_tr)
        proba = model.predict_proba(X_te)[:, 1]
        pred = (proba >= 0.5).astype(int)
        m = {"accuracy": accuracy_score(y_te, pred), "precision": precision_score(y_te, pred, zero_division=0),
             "recall": recall_score(y_te, pred), "f1": f1_score(y_te, pred),
             "roc_auc": roc_auc_score(y_te, proba), "train_seconds": time.time() - start}
        m = {k: round(float(v), 4) for k, v in m.items()}
        path = MODELS_DIR / f"risk_classifier_v{version}_{name}.joblib"
        joblib.dump(model, path, compress=3)
        params = {k: v for k, v in (model.get_params() if not hasattr(model, "steps")
                                    else model.steps[-1][1].get_params()).items()
                  if isinstance(v, (int, float, str, bool)) or v is None}
        with tracker.run(f"classification_v{version}_{name}") as run:
            run.set_tags({"task": "classification", "target": "high_risk (proxy)", "version": f"v{version}",
                          "data_sha256_12": data_hash})
            run.log_params({"algorithm": name, "n_features": len(FEATURES), **params})
            run.log_metrics(m)
            run.log_model(model, name=f"risk_classifier_{name}", registered_name="traffic_risk_classifier")
        _register(registry, "risk_classifier", version, name, path, m, params, data_hash)
        logger.info("Classifier v%d %s: accuracy %.3f precision %.3f recall %.3f F1 %.3f ROC AUC %.3f",
                    version, name, m["accuracy"], m["precision"], m["recall"], m["f1"], m["roc_auc"])
        rows.append({"model": f"v{version} {name}", **m})
        fitted[name] = (model, proba)

    fig, ax = plt.subplots(figsize=(6, 5))
    for name, (_, proba) in fitted.items():
        RocCurveDisplay.from_predictions(y_te, proba, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_title("ROC curves – proxy high-risk classifier (test 2017)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "classification_roc.png", dpi=130); plt.close(fig)
    logger.info("Saved figure %s", (FIG_DIR / "classification_roc.png").name)
    return pd.DataFrame(rows)


def train_regression(train, test, tracker, registry, data_hash):
    X_tr, y_tr, X_te, y_te = train[FEATURES], train["traffic_volume"], test[FEATURES], test["traffic_volume"]
    rows, preds = [], {}
    for version, (name, model) in enumerate(regression_models().items(), start=1):
        start = time.time()
        model.fit(X_tr, y_tr)
        pred = np.clip(model.predict(X_te), 0, None)
        m = {"mae": mean_absolute_error(y_te, pred), "rmse": root_mean_squared_error(y_te, pred),
             "r2": r2_score(y_te, pred), "train_seconds": time.time() - start}
        m = {k: round(float(v), 4) for k, v in m.items()}
        path = MODELS_DIR / f"volume_regressor_v{version}_{name}.joblib"
        joblib.dump(model, path, compress=3)
        params = {k: v for k, v in (model.get_params() if not hasattr(model, "steps")
                                    else model.steps[-1][1].get_params()).items()
                  if isinstance(v, (int, float, str, bool)) or v is None}
        with tracker.run(f"regression_v{version}_{name}") as run:
            run.set_tags({"task": "regression", "target": "traffic_volume", "version": f"v{version}",
                          "data_sha256_12": data_hash})
            run.log_params({"algorithm": name, "n_features": len(FEATURES), **params})
            run.log_metrics(m)
            run.log_model(model, name=f"volume_regressor_{name}", registered_name="traffic_volume_regressor")
        _register(registry, "volume_regressor", version, name, path, m, params, data_hash)
        logger.info("Regressor v%d %s: MAE %.1f RMSE %.1f R2 %.3f", version, name, m["mae"], m["rmse"], m["r2"])
        rows.append({"model": f"v{version} {name}", **m})
        preds[name] = pred

    best = min(rows, key=lambda r: r["mae"])["model"].split(" ", 1)[1]
    week = test["date_time"].between("2017-03-06", "2017-03-13")
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(test.loc[week, "date_time"], test.loc[week, "traffic_volume"], color="black", lw=1.2, label="Actual")
    ax.plot(test.loc[week, "date_time"], preds[best][week.to_numpy()], color="#E8833A", lw=1.2, label=f"Predicted ({best})")
    ax.plot(test.loc[week, "date_time"], preds["linear_regression"][week.to_numpy()], color="#8A94A6", lw=1,
            ls="--", label="Predicted (linear baseline)")
    ax.set(title="Hourly traffic: actual vs predicted, one test week (Mar 2017)", ylabel="Vehicles per hour")
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout(); fig.savefig(FIG_DIR / "regression_actual_vs_pred.png", dpi=130); plt.close(fig)
    logger.info("Saved figure %s", "regression_actual_vs_pred.png")
    return pd.DataFrame(rows), best


def promote(registry: list, task: str, metric: str, lower_is_better: bool) -> dict:
    cands = [r for r in registry if r["model_name"] == f"{task}_model"]
    best = (min if lower_is_better else max)(cands, key=lambda r: r["metrics"][metric])
    for r in cands:
        r["stage"] = "production" if r is best else "archived"
    logger.info("Promoted %s %s (%s) to production on %s = %s",
                task, best["version"], best["algorithm"], metric, best["metrics"][metric])
    return best


def run(df: pd.DataFrame) -> dict:
    train, test, _ = split(df)
    tracker = Tracker("smart-city-traffic")
    data_hash = file_hash(FEATURES_CSV)
    registry: list = []
    cls = train_classification(train, test, tracker, registry, data_hash)
    reg, _ = train_regression(train, test, tracker, registry, data_hash)
    best_cls = promote(registry, "risk_classifier", "f1", lower_is_better=False)
    best_reg = promote(registry, "volume_regressor", "mae", lower_is_better=True)
    (MODELS_DIR / "model_registry.json").write_text(json.dumps(registry, indent=2, default=str))
    cls.to_csv(RESULTS_DIR / "classification_metrics.csv", index=False)
    reg.to_csv(RESULTS_DIR / "regression_metrics.csv", index=False)
    logger.info("Saved model registry with %d model versions and metric tables", len(registry))
    return {"classification": cls, "regression": reg, "best_classifier": best_cls, "best_regressor": best_reg}
