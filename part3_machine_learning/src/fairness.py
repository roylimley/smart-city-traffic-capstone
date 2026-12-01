"""Part 3, Task 7 – how evenly are model errors spread across conditions?

Evaluates the production regression and classification models on the 2017
test year, broken down by day type, time of day, weather group and season.
Results feed the bias and fairness report.
"""
from __future__ import annotations

import json
import logging

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, mean_absolute_error, recall_score

from common import FEATURES, MODELS_DIR, RESULTS_DIR, split

logger = logging.getLogger(__name__)


def _prod(name):
    reg = json.loads((MODELS_DIR / "model_registry.json").read_text())
    e = next(r for r in reg if r["model_name"] == name and r["stage"] == "production")
    return joblib.load(MODELS_DIR.parent / e["file"])


def run(df: pd.DataFrame) -> pd.DataFrame:
    _, test, _ = split(df)
    test = test.copy()
    test["pred"] = np.clip(_prod("volume_regressor_model").predict(test[FEATURES]), 0, None)
    test["risk_pred"] = _prod("risk_classifier_model").predict(test[FEATURES])
    test["abs_err"] = (test["pred"] - test["traffic_volume"]).abs()
    test["weather_group"] = np.select(
        [test["weather_main"].isin(["Snow", "Thunderstorm", "Squall"]), test["weather_main"].isin(["Rain", "Drizzle"]),
         test["is_low_visibility"] == 1], ["Severe (snow/storm)", "Rain/drizzle", "Low visibility"], "Clear/cloudy")
    test["season"] = test["month"].map({12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring",
                                        5: "Spring", 6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn",
                                        10: "Autumn", 11: "Autumn"})
    rows = []
    for dim in ["day_type", "time_of_day", "weather_group", "season"]:
        for val, g in test.groupby(dim):
            pos = g["high_risk"] == 1
            rows.append({"dimension": dim, "group": val, "hours": len(g),
                         "mae": round(mean_absolute_error(g["traffic_volume"], g["pred"]), 1),
                         "mape_pct_daytime": round(100 * (g.loc[g["hour"].between(6, 20), "abs_err"]
                                                          / g.loc[g["hour"].between(6, 20), "traffic_volume"].clip(lower=100)).mean(), 1),
                         "risk_positives": int(pos.sum()),
                         "risk_recall": round(recall_score(g["high_risk"], g["risk_pred"]), 3) if pos.sum() >= 10 else None,
                         "risk_f1": round(f1_score(g["high_risk"], g["risk_pred"]), 3) if pos.sum() >= 10 else None})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "error_by_segment.csv", index=False)
    overall = mean_absolute_error(test["traffic_volume"], test["pred"])
    worst = out.loc[out["mae"].idxmax()]
    logger.info("Error by segment saved; overall MAE %.0f, worst group %s=%s (MAE %.0f, %.1fx overall)",
                overall, worst["dimension"], worst["group"], worst["mae"], worst["mae"] / overall)
    return out
