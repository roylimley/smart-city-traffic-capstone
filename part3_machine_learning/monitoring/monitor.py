"""Part 3, Tasks 6.4 and 6.5 – model monitoring and alerting.

Simulates running the production volume model on "live" data:
  * reference period: 2017 (the test year the model was validated on)
  * live period: Jan-Sep 2018, checked month by month
  * two extra simulated batches with injected problems, to show alerts firing

Checks per batch
  1. Feature distribution drift: Population Stability Index (PSI) of key inputs
     against the SAME calendar month in all historical years 2012-2017
     (traffic and weather are seasonal, so January is compared with January).
       PSI < 0.10 stable | 0.10-0.25 moderate | > 0.25 significant drift
  2. Prediction error drift: MAE of the batch / MAE of the same month in 2017
     (the out-of-sample test year).

Alert rules (designed to avoid alert fatigue):
  ALERT if  MAE ratio > 1.25                                   (model is 25 % worse)
       or   PSI > 0.25 on a CRITICAL input (hour, is_workday)  (pipeline / calendar problem)
       or   PSI > 0.50 on any input                            (extreme shift, e.g. faulty sensor)
  Weather inputs with PSI 0.25-0.50 are reported as "watch" only: SHAP shows
  weather drives about 5 % of predictions, and an unusually cold month is
  normal year-to-year variation, not a model fault.
Status: PASS / Normal, otherwise ALERT / Requires investigation (logged as WARNING).
Outputs: results/monitoring_summary.json, results/monitoring_batches.csv,
         monitoring/monitoring_dashboard.html, figures/monitoring.png
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from common import FEATURES, FIG_DIR, MODELS_DIR, RESULTS_DIR, split   # noqa: E402

logger = logging.getLogger(__name__)
MONITORED = ["temp_c", "hour", "weather_severity", "clouds_all", "is_workday"]
PSI_ALERT, PSI_WARN, PSI_EXTREME, MAE_RATIO_ALERT = 0.25, 0.10, 0.50, 1.25
CRITICAL = ["hour", "is_workday"]


def psi(ref: pd.Series, cur: pd.Series, bins: int = 10) -> float:
    """Population Stability Index with quantile bins from the reference data."""
    ref, cur = ref.dropna().to_numpy(float), cur.dropna().to_numpy(float)
    if len(np.unique(ref)) <= bins:                       # categorical / few levels
        cats = np.union1d(np.unique(ref), np.unique(cur))
        r = np.array([(ref == c).mean() for c in cats])
        c = np.array([(cur == c).mean() for c in cats])
    else:
        edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        r = np.histogram(ref, edges)[0] / len(ref)
        c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def load_production():
    registry = json.loads((MODELS_DIR / "model_registry.json").read_text())
    entry = next(r for r in registry if r["model_name"] == "volume_regressor_model" and r["stage"] == "production")
    return joblib.load(MODELS_DIR.parent / entry["file"]), entry


def check_batch(name: str, batch: pd.DataFrame, ref_err: pd.DataFrame, ref_dist: pd.DataFrame, model) -> dict:
    pred = np.clip(model.predict(batch[FEATURES]), 0, None)
    ref_pred = np.clip(model.predict(ref_err[FEATURES]), 0, None)
    mae = mean_absolute_error(batch["traffic_volume"], pred)
    ref_mae = mean_absolute_error(ref_err["traffic_volume"], ref_pred)
    ratio = mae / ref_mae
    psis = {f: round(psi(ref_dist[f], batch[f]), 3) for f in MONITORED}
    reasons, watch = [], []
    for f, v in psis.items():
        if v > PSI_EXTREME or (f in CRITICAL and v > PSI_ALERT):
            reasons.append(f"PSI {f}={v:.2f}")
        elif v > PSI_ALERT:
            watch.append(f"watch: PSI {f}={v:.2f}")
    if ratio > MAE_RATIO_ALERT:
        reasons.append(f"MAE {ratio:.2f}x reference")
    status = "ALERT / Requires investigation" if reasons else "PASS / Normal"
    row = {"batch": name, "rows": len(batch), "mae": round(mae, 1), "reference_mae": round(ref_mae, 1),
           "mae_ratio": round(ratio, 2), **{f"psi_{k}": v for k, v in psis.items()},
           "max_psi": max(psis.values()), "status": status, "reasons": "; ".join(reasons + watch)}
    if reasons:
        logger.warning("Monitoring ALERT for %s: %s", name, row["reasons"])
    else:
        logger.info("Monitoring PASS for %s: MAE ratio %.2f, max PSI %.2f %s", name, ratio, row["max_psi"],
                    "(" + "; ".join(watch) + ")" if watch else "")
    return row


def html_dashboard(table: pd.DataFrame, overall: str, entry: dict) -> str:
    def cell(v, kind):
        color = ""
        if kind == "psi":
            color = "#f8d7da" if v > PSI_EXTREME else ("#fff3cd" if v > PSI_WARN else "#d1e7dd")
        elif kind == "ratio":
            color = "#f8d7da" if v > MAE_RATIO_ALERT else "#d1e7dd"
        return f'<td style="background:{color}">{v}</td>'
    rows = []
    for r in table.itertuples():
        badge = "#C8423B" if r.status.startswith("ALERT") else "#2E8B57"
        rows.append("<tr><td>" + r.batch + "</td><td>" + f"{r.rows:,}" + "</td>"
                    + f"<td>{r.mae}</td>" + cell(r.mae_ratio, "ratio")
                    + "".join(cell(getattr(r, f"psi_{f}"), "psi") for f in MONITORED)
                    + f'<td><b style="color:{badge}">{r.status}</b><br><small>{r.reasons}</small></td></tr>')
    head = "".join(f"<th>PSI {f}</th>" for f in MONITORED)
    color = "#C8423B" if overall.startswith("ALERT") else "#2E8B57"
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Traffic model monitoring</title>
<style>body{{font-family:Arial,sans-serif;margin:24px;color:#13294B}}table{{border-collapse:collapse;font-size:13px}}
td,th{{border:1px solid #ccd;padding:6px 8px;text-align:center}}th{{background:#1F3B66;color:#fff}}
.status{{font-size:22px;font-weight:bold;color:{color}}}</style></head><body>
<h1>I-94 traffic volume model – monitoring dashboard</h1>
<p>Model: <b>{entry['version']} {entry['algorithm']}</b> (reference MAE on 2017 test data: {entry['metrics']['mae']:.0f} veh/h).
Live batches are compared with the same calendar month of 2017.</p>
<p class="status">Latest real batch: {overall}</p>
<p>Rules: ALERT if MAE &gt; {MAE_RATIO_ALERT}× the same month of 2017, or PSI &gt; {PSI_ALERT} on a critical input
({", ".join(CRITICAL)}), or PSI &gt; {PSI_EXTREME} on any input. Weather PSI between {PSI_ALERT} and {PSI_EXTREME} is shown as
"watch" (yellow). PSI compares each month with the same calendar month in 2012-2017.
The last two rows are <i>simulated</i> problems used to test the alerting.</p>
<table><tr><th>Batch</th><th>Rows</th><th>MAE</th><th>MAE ratio</th>{head}<th>Status</th></tr>{''.join(rows)}</table>
<p><img src="../figures/monitoring.png" width="900"></p></body></html>"""


def run(df: pd.DataFrame) -> dict:
    train, test, prod = split(df)
    history = pd.concat([train, test])
    model, entry = load_production()
    rows = []
    for month, batch in prod.groupby(prod["date_time"].dt.to_period("M")):
        ref_err = test[test["date_time"].dt.month == month.month]
        ref_dist = history[history["date_time"].dt.month == month.month]
        rows.append(check_batch(str(month), batch, ref_err, ref_dist, model))

    # Simulated incidents to prove the alerting works
    sep = prod[prod["date_time"].dt.month == 9]
    ref_sep = test[test["date_time"].dt.month == 9]
    dist_sep = history[history["date_time"].dt.month == 9]
    sensor = sep.copy()
    sensor["temp_c"] = sensor["temp_c"] + 12          # faulty temperature sensor (+12 °C bias)
    sensor["is_freezing"] = (sensor["temp_c"] <= 0).astype(int)
    rows.append(check_batch("SIMULATED: temp sensor +12°C", sensor, ref_sep, dist_sep, model))
    growth = sep.copy()
    growth["traffic_volume"] = (growth["traffic_volume"] * 1.30).round()   # demand shift (new development)
    rows.append(check_batch("SIMULATED: demand +30%", growth, ref_sep, dist_sep, model))

    table = pd.DataFrame(rows)
    table.to_csv(RESULTS_DIR / "monitoring_batches.csv", index=False)
    real = table[~table["batch"].str.startswith("SIMULATED")]
    latest = real.iloc[-1]
    n_alerts = int(real["status"].str.startswith("ALERT").sum())
    summary = {"model": f"{entry['version']} {entry['algorithm']}", "latest_batch": latest["batch"],
               "status": latest["status"], "reasons": latest["reasons"],
               "real_batches_checked": len(real), "real_batches_alerting": n_alerts,
               "simulated_batches_alerting": int(table[table["batch"].str.startswith("SIMULATED")]["status"]
                                                 .str.startswith("ALERT").sum())}
    (RESULTS_DIR / "monitoring_summary.json").write_text(json.dumps(summary, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    x = np.arange(len(table))
    colors = ["#C8423B" if s.startswith("ALERT") else "#2E8B57" for s in table["status"]]
    axes[0].bar(x, table["mae_ratio"], color=colors)
    axes[0].axhline(MAE_RATIO_ALERT, color="#C8423B", ls="--", lw=1)
    axes[0].set(title="Prediction error drift (MAE vs same month 2017)", ylabel="MAE ratio")
    axes[1].bar(x, table["max_psi"], color=colors)
    axes[1].axhline(PSI_EXTREME, color="#C8423B", ls="--", lw=1)
    axes[1].axhline(PSI_ALERT, color="#E8833A", ls="--", lw=1)
    axes[1].axhline(PSI_WARN, color="#E8833A", ls=":", lw=1)
    axes[1].set(title="Feature drift (largest PSI across monitored inputs)", ylabel="PSI")
    for ax in axes:
        ax.set_xticks(x, [b.replace("SIMULATED: ", "SIM\n") for b in table["batch"]], rotation=45, fontsize=7)
    fig.tight_layout(); fig.savefig(FIG_DIR / "monitoring.png", dpi=130); plt.close(fig)
    (HERE / "monitoring_dashboard.html").write_text(html_dashboard(table, latest["status"], entry))
    logger.info("Monitoring: %d real batches checked, %d alerting; latest (%s) = %s. Dashboard saved",
                len(real), n_alerts, latest["batch"], latest["status"])
    return summary
