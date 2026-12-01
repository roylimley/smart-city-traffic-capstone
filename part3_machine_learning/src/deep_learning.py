"""Part 3, Task 3 – neural network for demand prediction + SHAP explainability.

Model: a feed-forward neural network (multi-layer perceptron, 3 hidden layers,
ReLU, Adam, early stopping) predicting hourly traffic volume from the common
feature set. scikit-learn's MLPRegressor is used so the project runs without a
GPU or a deep-learning framework; the same architecture could be written in
Keras/PyTorch.

Explainability: SHAP values for the neural network itself.
  * If the `shap` package is installed: shap.KernelExplainer on the MLP and
    shap.TreeExplainer on the gradient-boosting model for comparison.
  * Otherwise: SHAP values estimated with Monte-Carlo permutation sampling
    (Strumbelj & Kononenko 2014, the method behind shap.SamplingExplainer).
    These are the same Shapley values, estimated by sampling feature orderings.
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
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import FEATURES, FIG_DIR, MODELS_DIR, RESULTS_DIR, split
from tracking import Tracker

logger = logging.getLogger(__name__)
SEED = 42

try:
    import shap
    HAVE_SHAP = True
except ImportError:
    shap = None
    HAVE_SHAP = False


def build_network() -> object:
    return make_pipeline(
        StandardScaler(),
        MLPRegressor(hidden_layer_sizes=(128, 64, 32), activation="relu", solver="adam",
                     alpha=1e-3, learning_rate_init=1e-3, batch_size=256, max_iter=200,
                     early_stopping=True, validation_fraction=0.15, n_iter_no_change=12,
                     random_state=SEED))


def sampling_shap(predict, X: np.ndarray, background: np.ndarray,
                  seed: int = SEED) -> tuple[np.ndarray, float]:
    """Monte-Carlo estimate of SHAP values (interventional, permutation sampling).

    For each row x and each random feature ordering, features are switched one
    at a time from a random background row to x; the change in the model output
    at each switch is that feature's marginal contribution. Averaging over
    orderings gives the Shapley value. One ordering is drawn per background row,
    so the values add up exactly to prediction - mean background prediction.
    Returns (values [n, p], expected_value).
    """
    rng = np.random.default_rng(seed)
    n, p = X.shape
    n_perm = len(background)
    phi = np.zeros((n, p))
    for i in range(n):
        batch = np.empty((n_perm, p + 1, p))
        perms = np.empty((n_perm, p), dtype=int)
        for m in range(n_perm):
            z = background[m].copy()
            order = rng.permutation(p)
            perms[m] = order
            batch[m, 0] = z
            for j, f in enumerate(order, start=1):
                z[f] = X[i, f]
                batch[m, j] = z
        out = predict(batch.reshape(-1, p)).reshape(n_perm, p + 1)
        deltas = np.diff(out, axis=1)
        for m in range(n_perm):
            phi[i, perms[m]] += deltas[m]
    phi /= n_perm
    expected = float(predict(background).mean())
    return phi, expected


def explain(model, X_explain: pd.DataFrame, X_background: pd.DataFrame, label: str):
    if HAVE_SHAP:
        logger.info("Using shap %s KernelExplainer for the %s", shap.__version__, label)
        bg = shap.kmeans(X_background, 30)
        explainer = shap.KernelExplainer(model.predict, bg)
        values = explainer.shap_values(X_explain, nsamples=300, silent=True)
        expected = float(explainer.expected_value)
        method = f"shap.KernelExplainer (shap {shap.__version__})"
    else:
        logger.warning("shap package not installed; estimating SHAP values by permutation sampling "
                       "(same Shapley values; 'pip install shap' to use the library)")
        values, expected = sampling_shap(lambda a: model.predict(pd.DataFrame(a, columns=FEATURES)),
                                         X_explain.to_numpy(float), X_background.to_numpy(float))
        method = (f"Monte-Carlo permutation sampling of Shapley values "
                  f"({len(X_background)} orderings x background rows per hour explained)")
    return np.asarray(values), expected, method


def plot_shap(values: np.ndarray, X: pd.DataFrame, expected: float, method: str, tag: str) -> pd.Series:
    imp = pd.Series(np.abs(values).mean(axis=0), index=X.columns).sort_values(ascending=False)
    top = imp.head(12).index[::-1]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].barh(top, imp[top], color="#2E6DB4")
    axes[0].set(title="Global importance: mean |SHAP value|", xlabel="Average impact on prediction (veh/h)")
    for k, f in enumerate(top):
        v = values[:, X.columns.get_loc(f)]
        x = X[f].to_numpy(float)
        span = x.max() - x.min()
        c = (x - x.min()) / span if span > 0 else np.full_like(x, 0.5)
        jitter = np.random.default_rng(k).uniform(-0.3, 0.3, len(v))
        sc = axes[1].scatter(v, np.full(len(v), k) + jitter, c=c, cmap="coolwarm", s=6, alpha=0.7)
    axes[1].set_yticks(range(len(top)), top)
    axes[1].axvline(0, color="grey", lw=0.8)
    axes[1].set(title="SHAP summary (colour = feature value, red = high)", xlabel="SHAP value (veh/h)")
    fig.colorbar(sc, ax=axes[1], label="Feature value (scaled)")
    fig.suptitle(f"Neural network explainability – {method}", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG_DIR / f"shap_summary_{tag}.png", dpi=130); plt.close(fig)
    logger.info("Saved figure shap_summary_%s.png", tag)
    return imp


def plot_local(values: np.ndarray, X: pd.DataFrame, expected: float, idx: int, when: str, pred: float, actual: float):
    contrib = pd.Series(values[idx], index=X.columns)
    top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(10)[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh([f"{f} = {X.iloc[idx][f]:.2f}" for f in top.index], top.values,
            color=["#C8423B" if v > 0 else "#2E6DB4" for v in top.values])
    ax.axvline(0, color="grey", lw=0.8)
    ax.set(title=f"Why the network predicted {pred:,.0f} veh/h for {when}\n"
                 f"(baseline {expected:,.0f}; actual {actual:,.0f})", xlabel="Contribution (veh/h)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "shap_local_example.png", dpi=130); plt.close(fig)
    logger.info("Saved figure shap_local_example.png")


def run(df: pd.DataFrame) -> dict:
    train, test, _ = split(df)
    X_tr, y_tr, X_te, y_te = train[FEATURES], train["traffic_volume"], test[FEATURES], test["traffic_volume"]
    model = build_network()
    start = time.time()
    model.fit(X_tr, y_tr)
    mlp = model.steps[-1][1]
    pred = np.clip(model.predict(X_te), 0, None)
    metrics = {"mae": mean_absolute_error(y_te, pred), "rmse": root_mean_squared_error(y_te, pred),
               "r2": r2_score(y_te, pred), "epochs": mlp.n_iter_, "train_seconds": time.time() - start}
    metrics = {k: round(float(v), 4) for k, v in metrics.items()}
    logger.info("Neural network: MAE %.1f RMSE %.1f R2 %.3f after %d epochs",
                metrics["mae"], metrics["rmse"], metrics["r2"], metrics["epochs"])
    path = MODELS_DIR / "volume_regressor_v4_neural_network.joblib"
    joblib.dump(model, path, compress=3)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(mlp.loss_curve_, label="training loss")
    ax2 = ax.twinx()
    ax2.plot(mlp.validation_scores_, color="#E8833A", label="validation R²")
    ax.set(title="Neural network training curve", xlabel="Epoch", ylabel="Loss (squared error / 2)")
    ax2.set_ylabel("Validation R²")
    fig.legend(loc="center right", frameon=False)
    fig.tight_layout(); fig.savefig(FIG_DIR / "nn_training_curve.png", dpi=130); plt.close(fig)
    logger.info("Saved figure nn_training_curve.png")

    tracker = Tracker("smart-city-traffic")
    with tracker.run("regression_v4_neural_network") as run_:
        run_.set_tags({"task": "regression", "target": "traffic_volume", "version": "v4"})
        run_.log_params({"algorithm": "MLPRegressor", "hidden_layers": "128-64-32", "activation": "relu",
                         "alpha": 1e-3, "batch_size": 256, "early_stopping": True})
        run_.log_metrics(metrics)
        run_.log_model(model, name="volume_regressor_neural_network",
                       registered_name="traffic_volume_regressor")

    # add to the model registry as v4
    reg_file = MODELS_DIR / "model_registry.json"
    registry = json.loads(reg_file.read_text()) if reg_file.exists() else []
    registry = [r for r in registry if not (r["model_name"] == "volume_regressor_model" and r["version"] == "v4")]
    registry.append({"model_name": "volume_regressor_model", "version": "v4", "algorithm": "neural_network_mlp",
                     "file": str(path.relative_to(MODELS_DIR.parent)), "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                     "train_period": "2012-10-02 to 2016-12-31", "test_period": "2017",
                     "features": len(FEATURES), "metrics": metrics, "stage": "candidate"})
    reg_file.write_text(json.dumps(registry, indent=2, default=str))

    # SHAP on a stratified sample of test hours
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(X_te), size=300, replace=False)
    X_exp = X_te.iloc[idx].reset_index(drop=True)
    X_bg = X_tr.sample(100, random_state=SEED)
    t0 = time.time()
    values, expected, method = explain(model, X_exp, X_bg, "neural network")
    logger.info("Computed SHAP values for %d test hours in %.0f s", len(X_exp), time.time() - t0)
    check = float(np.mean(np.abs(values.sum(axis=1) + expected - model.predict(X_exp))))
    logger.info("SHAP additivity check: mean |sum(SHAP)+baseline-prediction| = %.1f veh/h", check)
    imp = plot_shap(values, X_exp, expected, method, "neural_network")
    imp.round(2).to_csv(RESULTS_DIR / "shap_importance_neural_network.csv", header=["mean_abs_shap"])
    groups = {"hour of day": ["hour", "hour_sin", "hour_cos"],
              "day type (weekday/weekend/holiday)": ["day_of_week", "day_of_week_sin", "day_of_week_cos",
                                                     "is_weekend", "is_workday", "is_holiday"],
              "season (month)": ["month", "month_sin", "month_cos"],
              "weather and temperature": [f for f in FEATURES if f.startswith("weather_") or f in (
                  "temp_c", "rain_log1p", "snow_1h", "clouds_all", "is_low_visibility",
                  "is_precipitation", "is_heavy_weather", "is_freezing")]}
    grouped = {g: float(np.abs(values[:, [FEATURES.index(f) for f in fs]].sum(axis=1)).mean())
               for g, fs in groups.items()}
    total = sum(grouped.values())
    grouped_share = {g: round(100 * v / total, 1) for g, v in grouped.items()}
    logger.info("Grouped SHAP importance (%% of total): %s", grouped_share)
    # local example: a weekday 07:00 hour
    cand = np.where((X_exp["hour"] == 7) & (X_exp["is_workday"] == 1))[0]
    i = int(cand[0]) if len(cand) else 0
    row = test.iloc[idx[i]]
    plot_local(values, X_exp, expected, i, f"{row['date_time']:%a %d %b %Y %H:00}",
               float(model.predict(X_exp.iloc[[i]])[0]), float(row["traffic_volume"]))

    if HAVE_SHAP:
        from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: F401
        gbm = joblib.load(MODELS_DIR / "volume_regressor_v3_hist_gradient_boosting.joblib")
        tv = shap.TreeExplainer(gbm).shap_values(X_exp)
        shap.summary_plot(tv, X_exp, show=False, max_display=12)
        plt.title("TreeExplainer – gradient boosting (comparison)")
        plt.savefig(FIG_DIR / "shap_summary_gradient_boosting.png", dpi=130, bbox_inches="tight"); plt.close()
        logger.info("Saved figure shap_summary_gradient_boosting.png")

    out = {"metrics": metrics, "shap_method": method, "shap_additivity_error": round(check, 2),
           "top_features": imp.head(10).round(1).to_dict(),
           "grouped_importance_pct": grouped_share}
    (RESULTS_DIR / "deep_learning_summary.json").write_text(json.dumps(out, indent=2))
    return out
