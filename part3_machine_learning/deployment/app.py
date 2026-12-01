"""Part 3, Task 6.3 – Flask deployment mock-up.

Serves the production models listed in models/model_registry.json.

Run (from the repository root):
    python part3_machine_learning/deployment/app.py          # http://127.0.0.1:5000

Endpoints
    GET  /health                    service + model versions
    POST /predict/volume            {"datetime": "2018-10-03 08:00", "weather": "Rain", "temp_c": 9}
    POST /predict/risk              same input -> proxy high-risk probability
    POST /recommend                 {"date": "2018-10-03", "earliest": 6, "latest": 20, "duration": 1, "weather": "Clear"}
    GET  /monitoring/status         latest PASS / ALERT result from the monitoring job

Every prediction request is appended to deployment/prediction_log.csv so the
monitoring job can check live inputs for drift.
"""
from __future__ import annotations

import csv
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import joblib
from flask import Flask, jsonify, request

HERE = Path(__file__).resolve().parent
PART3 = HERE.parent
sys.path.insert(0, str(PART3 / "src"))
sys.path.insert(0, str(PART3))
from common import MODELS_DIR, RESULTS_DIR                  # noqa: E402
from feature_builder import build_rows                      # noqa: E402
from recommendation_system.recommender import recommend     # noqa: E402

logger = logging.getLogger(__name__)
PRED_LOG = HERE / "prediction_log.csv"


def load_production(model_name: str):
    registry = json.loads((MODELS_DIR / "model_registry.json").read_text())
    entry = next(r for r in registry if r["model_name"] == model_name and r["stage"] == "production")
    return joblib.load(PART3 / entry["file"]), entry


def create_app() -> Flask:
    app = Flask(__name__)
    vol_model, vol_entry = load_production("volume_regressor_model")
    risk_model, risk_entry = load_production("risk_classifier_model")
    logger.info("API loaded volume model %s and risk model %s", vol_entry["version"], risk_entry["version"])

    def parse_input(payload: dict):
        if not isinstance(payload, dict) or "datetime" not in payload:
            raise ValueError('JSON body must include "datetime", e.g. {"datetime": "2018-10-03 08:00"}')
        try:
            when = datetime.strptime(str(payload["datetime"]), "%Y-%m-%d %H:%M")
        except ValueError as exc:
            raise ValueError("datetime must be in the format YYYY-MM-DD HH:MM") from exc
        temp = payload.get("temp_c")
        X = build_rows(when.date(), [when.hour], weather=payload.get("weather", "Clouds"),
                       temp_c=None if temp is None else float(temp),
                       is_holiday=bool(payload.get("is_holiday", False)),
                       rain_mm=float(payload.get("rain_mm", 0)), snow_mm=float(payload.get("snow_mm", 0)))
        return when, X

    def log_prediction(endpoint: str, when, X, value: float) -> None:
        new = not PRED_LOG.exists()
        with open(PRED_LOG, "a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["logged_at", "endpoint", "datetime", "hour", "temp_c", "weather_severity", "prediction"])
            w.writerow([datetime.now().isoformat(timespec="seconds"), endpoint, when.isoformat(),
                        int(X["hour"].iloc[0]), float(X["temp_c"].iloc[0]), int(X["weather_severity"].iloc[0]),
                        round(value, 4)])

    @app.get("/health")
    def health():
        return jsonify(status="ok", volume_model=f"{vol_entry['version']} {vol_entry['algorithm']}",
                       risk_model=f"{risk_entry['version']} {risk_entry['algorithm']}")

    @app.post("/predict/volume")
    def predict_volume():
        try:
            when, X = parse_input(request.get_json(silent=True))
        except ValueError as exc:
            logger.error("Bad /predict/volume request: %s", exc)
            return jsonify(error=str(exc)), 400
        v = float(max(vol_model.predict(X)[0], 0))
        log_prediction("volume", when, X, v)
        level = "High" if v > 5500 else ("Medium" if v >= 4500 else "Low")
        logger.info("Predicted volume %.0f for %s", v, when)
        return jsonify(datetime=when.strftime("%Y-%m-%d %H:%M"), predicted_volume=round(v),
                       traffic_category=level, model_version=vol_entry["version"])

    @app.post("/predict/risk")
    def predict_risk():
        try:
            when, X = parse_input(request.get_json(silent=True))
        except ValueError as exc:
            logger.error("Bad /predict/risk request: %s", exc)
            return jsonify(error=str(exc)), 400
        p = float(risk_model.predict_proba(X)[0, 1])
        log_prediction("risk", when, X, p)
        return jsonify(datetime=when.strftime("%Y-%m-%d %H:%M"), high_risk_probability=round(p, 3),
                       high_risk=bool(p >= 0.5), model_version=risk_entry["version"],
                       note="Proxy label (high congestion + severe/low-visibility weather), not real accident data")

    @app.post("/recommend")
    def recommend_endpoint():
        body = request.get_json(silent=True) or {}
        try:
            day = datetime.strptime(str(body.get("date", "")), "%Y-%m-%d").date()
            res = recommend(day, int(body.get("earliest", 6)), int(body.get("latest", 20)),
                            int(body.get("duration", 1)), body.get("weather", "Clouds"),
                            body.get("temp_c"), body.get("is_holiday"))
        except ValueError as exc:
            logger.error("Bad /recommend request: %s", exc)
            return jsonify(error=str(exc) or "date must be YYYY-MM-DD"), 400
        res.pop("hourly")
        return jsonify(res)

    @app.get("/monitoring/status")
    def monitoring_status():
        f = RESULTS_DIR / "monitoring_summary.json"
        if not f.exists():
            return jsonify(status="UNKNOWN", detail="monitoring job has not run yet"), 404
        return jsonify(json.loads(f.read_text()))

    return app


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    create_app().run(host="127.0.0.1", port=5000, debug=False)
