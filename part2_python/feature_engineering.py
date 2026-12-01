"""Part 2, Task 2 – feature engineering with NumPy and pandas.

Turns the cleaned hourly data into an ML-ready table. Called by pipeline.py;
this module never configures logging handlers, it only uses getLogger(__name__).

Target / category logic (documented as required):
    congestion_category is DATA-DRIVEN: quartiles of traffic_volume computed on
    the cleaned data.
        volume <= Q1        -> "Low"
        Q1 < volume <= Q2   -> "Medium"
        Q2 < volume <= Q3   -> "High"
        volume > Q3         -> "Severe"
    The quartile thresholds are logged at DEBUG level.
    is_congested (brief, Part 1) = traffic_volume > 5,500 vehicles/hour.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

CONGESTION_THRESHOLD = 5500
LOW_VISIBILITY = {"Mist", "Fog", "Haze", "Smoke"}
PRECIPITATION = {"Rain", "Drizzle", "Snow", "Thunderstorm", "Squall"}
# 0 = benign ... 4 = severe; used for clustering and the proxy risk label
WEATHER_SEVERITY_SCORE = {"Clear": 0, "Clouds": 0, "Haze": 1, "Smoke": 1, "Mist": 1,
                          "Drizzle": 1, "Fog": 2, "Rain": 2, "Snow": 3,
                          "Squall": 4, "Thunderstorm": 4}
WEATHER_CATEGORIES = ["Clear", "Clouds", "Drizzle", "Fog", "Haze", "Mist", "Rain",
                      "Smoke", "Snow", "Squall", "Thunderstorm"]


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    dt = df["date_time"]
    df["hour"] = dt.dt.hour
    df["day_of_week"] = dt.dt.dayofweek          # Monday = 0
    df["day_name"] = dt.dt.day_name()
    df["month"] = dt.dt.month
    df["year"] = dt.dt.year
    df["date"] = dt.dt.date.astype(str)
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_holiday"] = (df["holiday"] != "None").astype(int)
    df["is_workday"] = ((df["is_weekend"] == 0) & (df["is_holiday"] == 0)).astype(int)
    df["day_type"] = np.where(df["is_holiday"] == 1, "Holiday",
                              np.where(df["is_weekend"] == 1, "Weekend", "Weekday"))
    df["is_rush_hour"] = (df["is_workday"].astype(bool) &
                          (df["hour"].between(6, 9) | df["hour"].between(15, 18))).astype(int)
    df["time_of_day"] = pd.cut(df["hour"], bins=[-1, 5, 9, 14, 18, 23],
                               labels=["Night", "Morning peak", "Midday", "Evening peak", "Evening"]).astype(str)
    # Cyclical encodings: hour 23 is next to hour 0, Sunday next to Monday, Dec next to Jan
    for col, period in (("hour", 24), ("day_of_week", 7), ("month", 12)):
        angle = 2 * np.pi * df[col] / period
        df[f"{col}_sin"] = np.sin(angle)
        df[f"{col}_cos"] = np.cos(angle)
    logger.info("Added %d time features (incl. sin/cos cyclical encodings of hour, day of week, month)", 18)
    return df


def add_weather_features(df: pd.DataFrame) -> pd.DataFrame:
    df["temp_c"] = df["temp"] - 273.15
    df["is_low_visibility"] = (df["weather_main"].isin(LOW_VISIBILITY) |
                               (df.get("any_low_visibility", 0) == 1)).astype(int)
    df["is_precipitation"] = (df["weather_main"].isin(PRECIPITATION) |
                              (df["rain_1h"] > 0) | (df["snow_1h"] > 0)).astype(int)
    df["is_heavy_weather"] = df["weather_description"].str.contains("heavy|thunderstorm|squall", regex=True).astype(int)
    df["is_freezing"] = (df["temp_c"] <= 0).astype(int)
    df["weather_severity"] = df["weather_main"].map(WEATHER_SEVERITY_SCORE).fillna(0).astype(int)
    # One-hot encode weather_main with a fixed category list so columns are stable
    weather = pd.Categorical(df["weather_main"], categories=WEATHER_CATEGORIES)
    dummies = pd.get_dummies(weather, prefix="weather", dtype=int)
    dummies.index = df.index
    df = pd.concat([df, dummies], axis=1)
    logger.info("Added weather features: temp_c, 5 indicators, severity score and %d one-hot columns",
                dummies.shape[1])
    logger.debug("Weather severity mapping: %s", WEATHER_SEVERITY_SCORE)
    return df


def add_scaled_features(df: pd.DataFrame) -> pd.DataFrame:
    # z-score standardisation
    for col in ("temp_c", "clouds_all"):
        mean, std = float(df[col].mean()), float(df[col].std(ddof=0))
        df[f"{col}_z"] = (df[col] - mean) / std
        logger.debug("Standardised %s: mean=%.4f std=%.4f", col, mean, std)
    # min-max normalisation to [0, 1]
    for col in ("temp_c", "rain_1h", "clouds_all"):
        lo, hi = float(df[col].min()), float(df[col].max())
        df[f"{col}_minmax"] = (df[col] - lo) / (hi - lo) if hi > lo else 0.0
        logger.debug("Min-max scaled %s: min=%.4f max=%.4f", col, lo, hi)
    # rain is heavily skewed (mostly 0) -> log transform
    df["rain_log1p"] = np.log1p(df["rain_1h"])
    logger.info("Added scaled features: z-scores (temp_c, clouds_all), min-max (temp_c, rain_1h, "
                "clouds_all) and log1p(rain_1h)")
    return df


def add_target(df: pd.DataFrame) -> pd.DataFrame:
    q1, q2, q3 = df["traffic_volume"].quantile([0.25, 0.5, 0.75]).to_numpy()
    logger.debug("Congestion quartile thresholds: Q1=%.1f Q2=%.1f Q3=%.1f", q1, q2, q3)
    conditions = [df["traffic_volume"] <= q1, df["traffic_volume"] <= q2, df["traffic_volume"] <= q3]
    df["congestion_category"] = np.select(conditions, ["Low", "Medium", "High"], default="Severe")
    df["congestion_level"] = df["congestion_category"].map({"Low": 0, "Medium": 1, "High": 2, "Severe": 3})
    df["is_congested"] = (df["traffic_volume"] > CONGESTION_THRESHOLD).astype(int)
    counts = df["congestion_category"].value_counts().to_dict()
    logger.debug("Congestion category counts: %s", counts)
    logger.info("Added targets: congestion_category (quartile-based), congestion_level, "
                "is_congested (>%d veh/h, %.1f%% of hours)", CONGESTION_THRESHOLD,
                100 * df["is_congested"].mean())
    return df


def build_features(clean_df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Feature engineering input shape: %d rows x %d columns", *clean_df.shape)
    df = clean_df.copy()
    df = add_time_features(df)
    df = add_weather_features(df)
    df = add_scaled_features(df)
    df = add_target(df)
    if df.isna().any().any():
        n = int(df.isna().any(axis=1).sum())
        logger.warning("%d rows contain missing values after feature engineering", n)
    logger.info("Feature engineering output shape: %d rows x %d columns (%d new)",
                df.shape[0], df.shape[1], df.shape[1] - clean_df.shape[1])
    return df
