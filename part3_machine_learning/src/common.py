"""Shared paths, data loading, proxy label and feature set for Part 3."""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

PART3 = Path(__file__).resolve().parents[1]
ROOT = PART3.parent
FEATURES_CSV = ROOT / "data" / "processed" / "traffic_features.csv"
MODELS_DIR = PART3 / "models"
FIG_DIR = PART3 / "figures"
RESULTS_DIR = PART3 / "results"
MLFLOW_DIR = PART3 / "mlflow"

# --- Proxy accident-risk label (no real accident data was provided) ---------
# High risk = High/Severe congestion (top half of volume, quartile-based)
#             AND (severe weather OR low visibility).
SEVERE_WEATHER = ["Thunderstorm", "Squall", "Snow"]
LOW_VISIBILITY = ["Mist", "Fog", "Haze", "Smoke"]

# --- Common feature set used by every supervised model ----------------------
TIME_FEATURES = ["hour", "day_of_week", "month", "is_weekend", "is_holiday", "is_workday",
                 "hour_sin", "hour_cos", "day_of_week_sin", "day_of_week_cos",
                 "month_sin", "month_cos"]
WEATHER_FEATURES = ["temp_c", "rain_log1p", "snow_1h", "clouds_all", "weather_severity",
                    "is_low_visibility", "is_precipitation", "is_heavy_weather", "is_freezing",
                    "weather_Clear", "weather_Clouds", "weather_Drizzle", "weather_Fog",
                    "weather_Haze", "weather_Mist", "weather_Rain", "weather_Smoke",
                    "weather_Snow", "weather_Squall", "weather_Thunderstorm"]
FEATURES = TIME_FEATURES + WEATHER_FEATURES

# --- Time-based split (no shuffling: the future must not leak into training) -
TRAIN_END = "2016-12-31 23:00:00"     # train: Oct 2012 - Dec 2016
TEST_END = "2017-12-31 23:00:00"      # test:  2017
                                      # 2018 is held back as "production" data for monitoring


def ensure_dirs() -> None:
    for d in (MODELS_DIR, FIG_DIR, RESULTS_DIR, MLFLOW_DIR):
        d.mkdir(parents=True, exist_ok=True)


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def load_features(path: Path = FEATURES_CSV) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run part2_python/pipeline.py first")
    df = pd.read_csv(path, parse_dates=["date_time"], keep_default_na=False, na_values=[""])
    missing = [c for c in FEATURES + ["traffic_volume", "congestion_category"] if c not in df.columns]
    if missing:
        raise ValueError(f"Feature file is missing columns: {missing}")
    df = add_proxy_label(df)
    logger.info("Loaded feature table %s: %d rows x %d columns", path.name, *df.shape)
    return df


def add_proxy_label(df: pd.DataFrame) -> pd.DataFrame:
    high_congestion = df["congestion_category"].isin(["High", "Severe"])
    risky_weather = df["weather_main"].isin(SEVERE_WEATHER) | (df["is_low_visibility"] == 1)
    df["high_risk"] = (high_congestion & risky_weather).astype(int)
    logger.info("Proxy label high_risk: %d positives (%.1f%% of hours) - NOT real accident data",
                int(df["high_risk"].sum()), 100 * df["high_risk"].mean())
    return df


def split(df: pd.DataFrame):
    train = df[df["date_time"] <= TRAIN_END]
    test = df[(df["date_time"] > TRAIN_END) & (df["date_time"] <= TEST_END)]
    prod = df[df["date_time"] > TEST_END]
    logger.info("Time-based split: train %d rows (to %s), test %d rows (2017), production %d rows (2018)",
                len(train), TRAIN_END[:10], len(test), len(prod))
    return train, test, prod
