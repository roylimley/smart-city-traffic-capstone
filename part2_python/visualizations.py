"""Part 2, Task 3 – Matplotlib visualisations of traffic patterns.

Called by pipeline.py. Each saved figure is logged at INFO with its path.
Interpretations of each figure are in part2_python/report.md.
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

BLUE, ORANGE, GREY, RED = "#2E6DB4", "#E8833A", "#8A94A6", "#C8423B"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "font.size": 10})


def _save(fig, out_dir: Path, name: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    try:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    except OSError as exc:
        logger.error("Could not save figure %s: %s", path, exc, exc_info=True)
        raise
    finally:
        plt.close(fig)
    try:
        shown = path.resolve().relative_to(Path.cwd())
    except ValueError:
        shown = path
    logger.info("Saved figure %s", shown)
    return path


def hourly_by_daytype(df: pd.DataFrame, out_dir: Path) -> Path:
    prof = df.groupby(["day_type", "hour"])["traffic_volume"].mean().unstack(0)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for col, color in (("Weekday", BLUE), ("Weekend", ORANGE), ("Holiday", GREY)):
        if col in prof:
            ax.plot(prof.index, prof[col], marker="o", ms=3, color=color, label=col)
    ax.axhline(5500, color=RED, ls="--", lw=1)
    ax.text(0.2, 5600, "Congestion threshold (5,500)", color=RED, fontsize=8)
    ax.set(title="Traffic demand by hour: weekdays have two commuter peaks",
           xlabel="Hour of day", ylabel="Average vehicles per hour", xticks=range(0, 24, 2))
    ax.legend(frameon=False)
    return _save(fig, out_dir, "01_hourly_by_day_type.png")


def volume_distribution(df: pd.DataFrame, out_dir: Path) -> Path:
    q = df["traffic_volume"].quantile([0.25, 0.5, 0.75])
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.hist(df["traffic_volume"], bins=60, color=BLUE, alpha=0.85)
    for (p, v), label in zip(q.items(), ["Q1", "Median", "Q3"]):
        ax.axvline(v, color=ORANGE, ls="--", lw=1)
        ax.text(v + 40, ax.get_ylim()[1] * 0.92, f"{label}\n{v:,.0f}", fontsize=8, color=ORANGE)
    ax.set(title="Traffic volume is bimodal: quiet nights vs busy days",
           xlabel="Vehicles per hour", ylabel="Number of hours")
    return _save(fig, out_dir, "02_volume_distribution.png")


def weather_impact(df: pd.DataFrame, out_dir: Path) -> Path:
    day = df[df["hour"].between(7, 18) & (df["is_workday"] == 1)]
    g = day.groupby("weather_main")["traffic_volume"].agg(["mean", "sem", "count"])
    g = g[g["count"] >= 30].sort_values("mean")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.barh(g.index, g["mean"], xerr=1.96 * g["sem"], color=BLUE, alpha=0.85, capsize=3)
    for i, (m, e, n) in enumerate(zip(g["mean"], 1.96 * g["sem"], g["count"])):
        ax.text(m + e + 100, i, f"{m:,.0f}  (n={n:,})", va="center", fontsize=8)
    ax.set(title="Weekday daytime (07-18h) traffic by weather: only snow clearly cuts demand",
           xlabel="Average vehicles per hour (bars = 95% CI)", xlim=(0, g["mean"].max() * 1.25))
    return _save(fig, out_dir, "03_weather_impact_daytime.png")


def temperature_vs_traffic(df: pd.DataFrame, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    hb = ax.hexbin(df["temp_c"], df["traffic_volume"], gridsize=45, cmap="Blues", mincnt=1)
    bins = pd.cut(df["temp_c"], np.arange(-30, 40, 5))
    med = df.groupby(bins, observed=True)["traffic_volume"].mean()
    ax.plot([b.mid for b in med.index], med.values, color=ORANGE, marker="o", label="Mean per 5 °C band")
    r = df["temp_c"].corr(df["traffic_volume"])
    ax.set(title=f"Temperature vs traffic: weak positive link (r = {r:.2f})",
           xlabel="Temperature (°C)", ylabel="Vehicles per hour")
    fig.colorbar(hb, ax=ax, label="Hours")
    ax.legend(frameon=False, loc="upper left")
    return _save(fig, out_dir, "04_temperature_vs_traffic.png")


def congestion_heatmap(df: pd.DataFrame, out_dir: Path) -> Path:
    pivot = df.pivot_table(index="day_of_week", columns="hour", values="is_congested", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(10, 3.8))
    im = ax.imshow(pivot.values * 100, aspect="auto", cmap="Reds", vmin=0, vmax=100)
    ax.set_yticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax.set_xticks(range(24))
    ax.set(title="Share of hours congested (>5,500 veh/h) by weekday and hour",
           xlabel="Hour of day")
    fig.colorbar(im, ax=ax, label="% of hours congested")
    return _save(fig, out_dir, "05_congestion_heatmap.png")


def monthly_trend(df: pd.DataFrame, out_dir: Path) -> Path:
    m = df.set_index("date_time")["traffic_volume"].resample("MS").agg(["mean", "count"])
    m.loc[m["count"] < 24 * 7, "mean"] = np.nan          # hide months with < 1 week of data
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(m.index, m["mean"], color=BLUE, marker="o", ms=3)
    ax.set(title="Monthly average traffic (gaps = missing sensor data)",
           ylabel="Average vehicles per hour")
    return _save(fig, out_dir, "06_monthly_trend.png")


def make_all(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    paths = []
    for fn in (hourly_by_daytype, volume_distribution, weather_impact,
               temperature_vs_traffic, congestion_heatmap, monthly_trend):
        paths.append(fn(df, out_dir))
    logger.info("All %d figures saved to %s", len(paths), out_dir.name + "/")
    return paths
