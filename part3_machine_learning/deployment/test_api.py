"""Smoke test for the Flask deployment mock-up (no server needed).

Run from the repository root:
    python part3_machine_learning/deployment/test_api.py

Calls every endpoint with Flask's test client, checks status codes, and saves
the responses to deployment/sample_responses.json as evidence.
"""
import json
import logging
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from app import create_app  # noqa: E402

logger = logging.getLogger(__name__)

CASES = [
    ("GET", "/health", None, 200),
    ("POST", "/predict/volume", {"datetime": "2018-10-03 08:00", "weather": "Clear", "temp_c": 9}, 200),
    ("POST", "/predict/volume", {"datetime": "2018-10-06 08:00", "weather": "Clear", "temp_c": 9}, 200),
    ("POST", "/predict/volume", {"datetime": "2018-12-12 17:00", "weather": "Snow", "temp_c": -8, "snow_mm": 0.3}, 200),
    ("POST", "/predict/risk", {"datetime": "2018-12-12 17:00", "weather": "Snow", "temp_c": -8}, 200),
    ("POST", "/predict/risk", {"datetime": "2018-12-12 03:00", "weather": "Clear", "temp_c": -8}, 200),
    ("POST", "/recommend", {"date": "2018-10-03", "earliest": 6, "latest": 20, "duration": 1, "weather": "Clear"}, 200),
    ("GET", "/monitoring/status", None, 200),
    ("POST", "/predict/volume", {"datetime": "03/10/2018 8am"}, 400),          # malformed date
    ("POST", "/predict/volume", {"datetime": "2018-10-03 08:00", "weather": "Tornado"}, 400),
]


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    client = create_app().test_client()
    results, failures = [], 0
    for method, url, body, expected in CASES:
        resp = client.get(url) if method == "GET" else client.post(url, json=body)
        ok = resp.status_code == expected
        failures += not ok
        results.append({"request": f"{method} {url}", "body": body, "status": resp.status_code,
                        "expected": expected, "pass": ok, "response": resp.get_json()})
        (logger.info if ok else logger.error)("%s %s -> %d (expected %d)", method, url, resp.status_code, expected)
    (HERE / "sample_responses.json").write_text(json.dumps(results, indent=2))
    logger.info("API smoke test: %d/%d passed", len(CASES) - failures, len(CASES))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
