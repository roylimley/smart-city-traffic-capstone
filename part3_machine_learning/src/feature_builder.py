"""Build model-ready feature rows from simple user inputs (date, hour, weather).

Used by the recommendation system and the API so both produce exactly the same
features as part2_python/feature_engineering.py.
"""
from __future__ import annotations

from datetime import date as date_cls

import numpy as np
import pandas as pd

from common import FEATURES, FEATURES_CSV

WEATHER_TYPES = ["Clear", "Clouds", "Drizzle", "Fog", "Haze", "Mist", "Rain",
                 "Smoke", "Snow", "Squall", "Thunderstorm"]
SEVERITY = {"Clear": 0, "Clouds": 0, "Haze": 1, "Smoke": 1, "Mist": 1, "Drizzle": 1,
            "Fog": 2, "Rain": 2, "Snow": 3, "Squall": 4, "Thunderstorm": 4}
LOW_VIS = {"Mist", "Fog", "Haze", "Smoke"}
PRECIP = {"Rain", "Drizzle", "Snow", "Thunderstorm", "Squall"}
_MONTHLY_TEMP: dict | None = None


def monthly_temp_c(month: int) -> float:
    """Median temperature for the month in the historical data (used when none is given)."""
    global _MONTHLY_TEMP
    if _MONTHLY_TEMP is None:
        t = pd.read_csv(FEATURES_CSV, usecols=["month", "temp_c"])
        _MONTHLY_TEMP = t.groupby("month")["temp_c"].median().round(1).to_dict()
    return float(_MONTHLY_TEMP[month])


def normalise_weather(w: str | None) -> str:
    if not w:
        return "Clouds"
    w = w.strip().title()
    if w not in WEATHER_TYPES:
        raise ValueError(f"Unknown weather '{w}'. Choose from: {', '.join(WEATHER_TYPES)}")
    return w


def build_rows(day: date_cls, hours, weather: str = "Clouds", temp_c: float | None = None,
               is_holiday: bool = False, rain_mm: float = 0.0, snow_mm: float = 0.0,
               clouds_pct: float | None = None) -> pd.DataFrame:
    weather = normalise_weather(weather)
    hours = list(hours)
    for h in hours:
        if not 0 <= int(h) <= 23:
            raise ValueError(f"Hour must be 0-23, got {h}")
    if temp_c is None:
        temp_c = monthly_temp_c(day.month)
    if not -50 <= temp_c <= 50:
        raise ValueError(f"Temperature {temp_c} °C is outside the plausible range -50..50")
    if clouds_pct is None:
        clouds_pct = {"Clear": 1, "Clouds": 75}.get(weather, 90)
    dow = day.weekday()
    is_weekend = int(dow >= 5)
    rows = []
    for h in hours:
        r = {"hour": h, "day_of_week": dow, "month": day.month, "is_weekend": is_weekend,
             "is_holiday": int(is_holiday), "is_workday": int(not is_weekend and not is_holiday),
             "hour_sin": np.sin(2 * np.pi * h / 24), "hour_cos": np.cos(2 * np.pi * h / 24),
             "day_of_week_sin": np.sin(2 * np.pi * dow / 7), "day_of_week_cos": np.cos(2 * np.pi * dow / 7),
             "month_sin": np.sin(2 * np.pi * day.month / 12), "month_cos": np.cos(2 * np.pi * day.month / 12),
             "temp_c": temp_c, "rain_log1p": np.log1p(rain_mm), "snow_1h": snow_mm, "clouds_all": clouds_pct,
             "weather_severity": SEVERITY[weather], "is_low_visibility": int(weather in LOW_VIS),
             "is_precipitation": int(weather in PRECIP or rain_mm > 0 or snow_mm > 0),
             "is_heavy_weather": int(weather in ("Thunderstorm", "Squall")), "is_freezing": int(temp_c <= 0)}
        for w in WEATHER_TYPES:
            r[f"weather_{w}"] = int(weather == w)
        rows.append(r)
    return pd.DataFrame(rows)[FEATURES]
