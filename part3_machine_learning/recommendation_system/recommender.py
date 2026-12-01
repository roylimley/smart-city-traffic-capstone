"""Part 3, Task 5 – Travel-timing recommendation system for the I-94 corridor.

The dataset covers one road, so the system recommends WHEN to travel rather
than which route. For a requested date, weather and time range it:

  1. predicts the traffic volume for every hour with the production regression
     model (from models/model_registry.json),
  2. blends that with the historical congestion probability for the same day
     type and hour (how often volume > 5,500),
  3. ranks every possible departure window of the requested length, and
  4. returns the best windows plus a plain-language recommendation.

Command line (from the repository root):
    python part3_machine_learning/recommendation_system/recommender.py --date 2018-10-03 --earliest 6 --latest 20
    python part3_machine_learning/recommendation_system/recommender.py --date 2018-12-15 --weather Snow --duration 2
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from common import FEATURES_CSV, MODELS_DIR, RESULTS_DIR   # noqa: E402
from feature_builder import build_rows, normalise_weather  # noqa: E402

logger = logging.getLogger(__name__)
CONGESTION = 5500
# Federal holidays by (month, day) for quick checks; floating holidays are detected from the data's calendar
FIXED_HOLIDAYS = {(1, 1): "New Years Day", (7, 4): "Independence Day", (11, 11): "Veterans Day",
                  (12, 25): "Christmas Day"}


@lru_cache(maxsize=1)
def load_production_model():
    registry = json.loads((MODELS_DIR / "model_registry.json").read_text())
    prod = [r for r in registry if r["model_name"] == "volume_regressor_model" and r["stage"] == "production"]
    if not prod:
        raise FileNotFoundError("No production volume model in the registry - run run_all.py --steps train")
    entry = prod[0]
    model = joblib.load(MODELS_DIR.parent / entry["file"])
    logger.info("Loaded production model %s %s (MAE %.0f)", entry["version"], entry["algorithm"],
                entry["metrics"]["mae"])
    return model, entry


@lru_cache(maxsize=1)
def congestion_history() -> pd.DataFrame:
    h = pd.read_csv(FEATURES_CSV, usecols=["day_type", "hour", "traffic_volume", "is_congested"])
    return h.groupby(["day_type", "hour"]).agg(p_congested=("is_congested", "mean"),
                                               hist_avg=("traffic_volume", "mean"))


def level(v: float) -> str:
    return "heavy" if v > CONGESTION else ("moderate" if v >= 4500 else "light")


def fmt_hour(h: int) -> str:
    return datetime(2000, 1, 1, h % 24).strftime("%I:%M %p").lstrip("0")


def recommend(day: date, earliest: int = 6, latest: int = 20, duration: int = 1,
              weather: str = "Clouds", temp_c: float | None = None, is_holiday: bool | None = None,
              top_n: int = 3) -> dict:
    if not (0 <= earliest <= 23 and 0 <= latest <= 23 and earliest <= latest):
        raise ValueError("earliest/latest must be hours 0-23 with earliest <= latest")
    if not 1 <= duration <= 4 or earliest + duration - 1 > latest:
        raise ValueError("duration must be 1-4 hours and fit between earliest and latest")
    weather = normalise_weather(weather)
    if is_holiday is None:
        is_holiday = (day.month, day.day) in FIXED_HOLIDAYS
    day_type = "Holiday" if is_holiday else ("Weekend" if day.weekday() >= 5 else "Weekday")

    model, entry = load_production_model()
    hours = list(range(earliest, latest + 1))
    X = build_rows(day, hours, weather=weather, temp_c=temp_c, is_holiday=is_holiday)
    pred = np.clip(model.predict(X), 0, None)
    hist = congestion_history().loc[day_type].reindex(hours)
    table = pd.DataFrame({"hour": hours, "predicted_volume": pred.round(0),
                          "p_congested_hist": hist["p_congested"].to_numpy().round(3)})
    # score: predicted volume, penalised by historical congestion risk (both scaled 0-1)
    table["score"] = table["predicted_volume"] / 7500 + 0.5 * table["p_congested_hist"]

    windows = []
    for start in range(earliest, latest - duration + 2):
        seg = table[(table["hour"] >= start) & (table["hour"] < start + duration)]
        windows.append({"start": start, "end": start + duration,
                        "avg_predicted_volume": float(seg["predicted_volume"].mean()),
                        "max_congestion_risk": float(seg["p_congested_hist"].max()),
                        "score": float(seg["score"].mean())})
    ranked = sorted(windows, key=lambda w: w["score"])
    best, worst = ranked[:top_n], ranked[-1]

    b = best[0]
    saving = (worst["avg_predicted_volume"] - b["avg_predicted_volume"]) / max(worst["avg_predicted_volume"], 1)
    wx = "" if weather in ("Clear", "Clouds") else f" in {weather.lower()}"
    text = (f"For a {day_type.lower()} journey on {day:%A %d %B %Y}{wx}, consider travelling between "
            f"{fmt_hour(b['start'])} and {fmt_hour(b['end'])}, when traffic is expected to be {level(b['avg_predicted_volume'])} "
            f"(about {b['avg_predicted_volume']:,.0f} vehicles/hour). Avoid {fmt_hour(worst['start'])}–{fmt_hour(worst['end'])}, "
            f"which is expected to be {level(worst['avg_predicted_volume'])} (about {worst['avg_predicted_volume']:,.0f} "
            f"vehicles/hour). The recommended window has about {saving:.0%} less traffic.")
    if weather in ("Snow", "Thunderstorm", "Squall", "Fog"):
        text += f" {weather} reduces visibility and grip: allow extra time and keep a longer following distance."
    logger.info("Recommendation for %s (%s, %s, %d-%dh, %dh): best %02d:00, worst %02d:00",
                day, day_type, weather, earliest, latest, duration, b["start"], worst["start"])
    return {"date": day.isoformat(), "day_type": day_type, "weather": weather,
            "model_version": f"{entry['version']} {entry['algorithm']}",
            "best_windows": best, "avoid_window": worst, "recommendation": text,
            "hourly": table.to_dict("records")}


def demo() -> list:
    """Run example scenarios and save them for the report."""
    scenarios = [
        dict(day=date(2018, 10, 3), earliest=6, latest=20, duration=1, weather="Clear"),
        dict(day=date(2018, 10, 6), earliest=8, latest=20, duration=2, weather="Clouds"),
        dict(day=date(2018, 12, 12), earliest=6, latest=10, duration=1, weather="Snow"),
        dict(day=date(2018, 12, 25), earliest=8, latest=20, duration=1, weather="Clear"),
    ]
    out = [recommend(**s) for s in scenarios]
    for r in out:
        r.pop("hourly")
    (RESULTS_DIR / "recommendation_examples.json").write_text(json.dumps(out, indent=2))
    logger.info("Saved %d recommendation examples", len(out))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="When should I travel on I-94 westbound?")
    ap.add_argument("--date", required=True, help="YYYY-MM-DD")
    ap.add_argument("--earliest", type=int, default=6)
    ap.add_argument("--latest", type=int, default=20)
    ap.add_argument("--duration", type=int, default=1, help="window length in hours (1-4)")
    ap.add_argument("--weather", default="Clouds")
    ap.add_argument("--temp", type=float, help="temperature in °C (default: typical for the month)")
    ap.add_argument("--holiday", action="store_true", help="treat the date as a public holiday")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    try:
        day = datetime.strptime(args.date, "%Y-%m-%d").date()
        res = recommend(day, args.earliest, args.latest, args.duration, args.weather, args.temp,
                        True if args.holiday else None)
    except ValueError as exc:
        logger.error("Invalid input: %s", exc)
        return 2
    print(res["recommendation"])
    print("\nTop windows:")
    for w in res["best_windows"]:
        print(f"  {w['start']:02d}:00-{w['end']:02d}:00  ~{w['avg_predicted_volume']:,.0f} veh/h, "
              f"historical congestion risk {w['max_congestion_risk']:.0%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
