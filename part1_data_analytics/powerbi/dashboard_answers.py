"""Part 1, Task 4: compute every number the Power BI dashboard shows, and draw
preview images of each visual, so the dashboard can be checked against them.

It applies exactly the same transformations as power_query.m (raw rows,
Hour, Celsius, Traffic Category), so the numbers match what Power BI shows.

Usage (from the repository root):
    python part1_data_analytics/powerbi/dashboard_answers.py
"""
import json
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
RAW_CSV = ROOT / "data" / "raw" / "Metro_Interstate_Traffic_Volume.csv"
OUT = Path(__file__).resolve().parent
PREVIEW = OUT / "preview"


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date_time"] = pd.to_datetime(df["date_time"])
    df["Hour"] = df["date_time"].dt.hour
    df["Date"] = df["date_time"].dt.normalize()
    df["Year"] = df["date_time"].dt.year
    df["Temperature (C)"] = (df["temp"] - 273.15).where(df["temp"] > 0)
    df["Traffic Category"] = pd.cut(df["traffic_volume"], [-1, 4499, 5500, 10**6],
                                    labels=["Low", "Medium", "High"])
    return df


def main() -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    try:
        raw = pd.read_csv(RAW_CSV, keep_default_na=False)
    except (OSError, pd.errors.ParserError) as exc:
        logger.error("Could not read %s: %s", RAW_CSV, exc, exc_info=True)
        return 1
    df = prepare(raw)
    PREVIEW.mkdir(exist_ok=True)
    ans = {}

    # 4.1 Data quality
    ans["rows"], ans["columns_raw"] = raw.shape
    ans["columns_after_power_query"] = raw.shape[1] + 7
    ans["true_null_values"] = int(raw.isna().sum().sum())
    ans["holiday_text_None_rows"] = int((raw["holiday"] == "None").sum())
    ans["temp_zero_kelvin_rows"] = int((raw["temp"] == 0).sum())
    ans["rain_over_100mm_rows"] = int((raw["rain_1h"] > 100).sum())
    ans["exact_duplicate_rows"] = int(raw.duplicated().sum())
    ans["repeated_timestamps"] = int(raw["date_time"].duplicated().sum())
    ans["traffic_category_counts"] = df["Traffic Category"].value_counts().reindex(
        ["Low", "Medium", "High"]).astype(int).to_dict()

    # 4.3 KPI cards
    ans["kpi_total_hours_analysed_rows"] = int(len(df))
    ans["kpi_distinct_hours"] = int(df["date_time"].nunique())
    ans["kpi_average_traffic_volume"] = round(float(df["traffic_volume"].mean()), 1)
    ans["kpi_average_temperature_c"] = round(float(df["Temperature (C)"].mean()), 2)

    # A. Daily average trends 2015-2017
    daily = (df[df["Year"].between(2015, 2017)].groupby("Date")["traffic_volume"].mean())
    ans["daily_avg_by_year"] = {int(y): round(float(v), 0) for y, v in
                                daily.groupby(daily.index.year).mean().items()}
    fig, ax = plt.subplots(figsize=(11, 4))
    for y, s in daily.groupby(daily.index.year):
        ax.plot(s.index, s.values, lw=0.8, label=str(y))
    ax.set(title="A. Daily average traffic, 2015–2017", ylabel="Avg vehicles per hour")
    ax.legend(); fig.tight_layout(); fig.savefig(PREVIEW / "A_daily_trend.png", dpi=120); plt.close(fig)

    # B. Hourly pattern 2017
    hourly = df[df["Year"] == 2017].groupby("Hour")["traffic_volume"].mean().round(0)
    ans["hourly_2017"] = {int(h): float(v) for h, v in hourly.items()}
    ans["hourly_2017_peak_hour"] = int(hourly.idxmax())
    ans["hourly_2017_lowest_hour"] = int(hourly.idxmin())
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(hourly.index, hourly.values, color="#2E6DB4")
    ax.set(title="B. Average traffic by hour, 2017", xlabel="Hour", ylabel="Avg vehicles per hour",
           xticks=range(24))
    fig.tight_layout(); fig.savefig(PREVIEW / "B_hourly_2017.png", dpi=120); plt.close(fig)

    # C. Weather impact
    w = df.groupby("weather_main")["traffic_volume"].agg(["mean", "count"]).sort_values("mean", ascending=False)
    ans["weather_avg_volume"] = {k: {"avg": round(float(r["mean"]), 1), "hours": int(r["count"])}
                                 for k, r in w.iterrows()}
    ans["weather_highest"] = w.index[0]
    ans["weather_lowest"] = w.index[-1]
    ans["weather_difference"] = round(float(w["mean"].iloc[0] - w["mean"].iloc[-1]), 1)
    big = w[w["count"] >= 100]
    ans["weather_highest_ignoring_rare(<100h)"] = big.index[0]
    ans["weather_lowest_ignoring_rare(<100h)"] = big.index[-1]
    ans["weather_difference_ignoring_rare"] = round(float(big["mean"].iloc[0] - big["mean"].iloc[-1]), 1)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.barh(w.index[::-1], w["mean"][::-1], color="#2E6DB4")
    ax.set(title="C. Average traffic by weather condition", xlabel="Avg vehicles per hour")
    fig.tight_layout(); fig.savefig(PREVIEW / "C_weather.png", dpi=120); plt.close(fig)

    # D. Temperature vs traffic
    t = df.dropna(subset=["Temperature (C)"])
    bins = pd.cut(t["Temperature (C)"], range(-30, 40, 5))
    by_bin = t.groupby(bins, observed=True)["traffic_volume"].agg(["mean", "count"])
    ans["avg_volume_by_5C_band"] = {str(k): {"avg": round(float(r["mean"]), 0), "hours": int(r["count"])}
                                    for k, r in by_bin.iterrows()}
    top = by_bin[by_bin["count"] >= 200]["mean"].idxmax()
    ans["highest_traffic_temperature_band_c"] = str(top)
    ans["temperature_outliers"] = {
        "zero_kelvin_rows": ans["temp_zero_kelvin_rows"],
        "zero_or_near_zero_volume_rows": int((df["traffic_volume"] < 100).sum()),
        "coldest_valid_c": round(float(t["Temperature (C)"].min()), 1),
        "hottest_c": round(float(t["Temperature (C)"].max()), 1),
    }
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(df["temp"] - 273.15, df["traffic_volume"], s=2, alpha=0.15, color="#2E6DB4")
    ax.set(title="D. Temperature vs traffic volume (0 K rows appear at -273 °C)",
           xlabel="Temperature (°C)", ylabel="Vehicles per hour")
    fig.tight_layout(); fig.savefig(PREVIEW / "D_temp_scatter.png", dpi=120); plt.close(fig)

    (OUT / "dashboard_answers.json").write_text(json.dumps(ans, indent=2, default=str))
    logger.info("Saved dashboard_answers.json and 4 preview images to %s", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
