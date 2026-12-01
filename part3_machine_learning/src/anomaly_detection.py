"""Part 3, Task 4 (additional advanced technique) – self-supervised anomaly detection.

The primary advanced technique in this project is MLflow experiment tracking
(see tracking.py and mlflow/). This module adds a second one that runs without
extra libraries: a self-supervised autoencoder.

Idea: each complete day is a 24-value traffic profile. A small neural network
is trained to reproduce its own input through a 6-unit bottleneck (the input
is its own label, so no human labels are needed). It learns what "normal"
weekday and weekend shapes look like. Days it cannot reconstruct well are
flagged as anomalies, for example sensor outages, closures or unusual holidays.
"""
from __future__ import annotations

import json
import logging

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor

from common import FIG_DIR, RESULTS_DIR, TRAIN_END

logger = logging.getLogger(__name__)
SEED = 42
SCALE = 7500.0          # ~max hourly volume; keeps inputs in [0, 1]


def daily_profiles(df: pd.DataFrame) -> pd.DataFrame:
    wide = df.pivot_table(index="date", columns="hour", values="traffic_volume", aggfunc="first")
    complete = wide.dropna()
    logger.info("Built %d complete daily profiles (dropped %d incomplete days)",
                len(complete), len(wide) - len(complete))
    return complete


def run(df: pd.DataFrame) -> dict:
    prof = daily_profiles(df)
    X = prof.to_numpy() / SCALE
    dates = pd.to_datetime(prof.index)
    train_mask = dates <= pd.Timestamp(TRAIN_END)
    ae = MLPRegressor(hidden_layer_sizes=(16, 6, 16), activation="relu", max_iter=2000,
                      alpha=1e-4, learning_rate_init=3e-3, random_state=SEED)
    ae.fit(X[train_mask], X[train_mask])                     # input = target (self-supervised)
    recon = ae.predict(X)
    err = np.sqrt(((recon - X) ** 2).mean(axis=1)) * SCALE   # RMSE in vehicles/hour
    threshold = float(np.quantile(err[train_mask], 0.98))
    logger.debug("Autoencoder reconstruction RMSE: median %.1f, threshold (98th pct of training) %.1f",
                 float(np.median(err)), threshold)
    day_info = df.groupby("date").agg(day_type=("day_type", "first"), holiday=("holiday", "first"),
                                      weather=("weather_main", lambda s: s.mode().iloc[0]),
                                      total=("traffic_volume", "sum"))
    res = pd.DataFrame({"date": prof.index, "reconstruction_rmse": err.round(1),
                        "anomaly": (err > threshold).astype(int)}).set_index("date").join(day_info)
    res.to_csv(RESULTS_DIR / "anomaly_scores_daily.csv")
    anomalies = res[res["anomaly"] == 1].sort_values("reconstruction_rmse", ascending=False)
    logger.warning("Self-supervised detector flagged %d of %d days as anomalous (threshold %.0f veh/h RMSE)",
                   len(anomalies), len(res), threshold)
    hol_share = float((anomalies["holiday"] != "None").mean()) if len(anomalies) else 0.0
    logger.info("Share of flagged days that are public holidays: %.0f%%", 100 * hol_share)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    axes[0].scatter(pd.to_datetime(res.index), res["reconstruction_rmse"], s=6,
                    c=np.where(res["anomaly"] == 1, "#C8423B", "#2E6DB4"))
    axes[0].axhline(threshold, color="#C8423B", ls="--", lw=1)
    axes[0].set(title="Daily reconstruction error (red = anomaly)", ylabel="RMSE (veh/h)")
    hours = np.arange(24)
    top = anomalies.head(3).index
    for d in top:
        i = list(prof.index).index(d)
        line, = axes[1].plot(hours, X[i] * SCALE, lw=1.6, label=f"{d} actual")
        axes[1].plot(hours, recon[i] * SCALE, lw=1, ls="--", color=line.get_color())
    axes[1].set(title="Top anomalies: actual (solid) vs 'normal' reconstruction (dashed)",
                xlabel="Hour", ylabel="Vehicles per hour")
    axes[1].legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(FIG_DIR / "anomaly_detection.png", dpi=130); plt.close(fig)
    logger.info("Saved figure anomaly_detection.png")

    summary = {"days_scored": int(len(res)), "threshold_rmse": round(threshold, 1),
               "anomalous_days": int(len(anomalies)), "share_holidays": round(hol_share, 3),
               "top_10": anomalies.head(10).reset_index()[["date", "reconstruction_rmse", "day_type",
                                                           "holiday", "total"]].to_dict("records")}
    (RESULTS_DIR / "anomaly_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary
