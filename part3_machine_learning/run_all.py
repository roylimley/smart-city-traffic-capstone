"""Part 3 entry point – runs every machine-learning step in order.

Usage (from the repository root, after part2_python/pipeline.py has run):
    python part3_machine_learning/run_all.py                 # all steps
    python part3_machine_learning/run_all.py --steps train unsupervised
    python part3_machine_learning/run_all.py --debug

Steps: train, unsupervised, deep, anomaly, recommend, monitor, fairness
Logging is configured only here: console + part3_machine_learning/logs/part3.log
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE))

logger = logging.getLogger(__name__)
STEPS = ["train", "unsupervised", "deep", "anomaly", "recommend", "monitor", "fairness"]


def setup_logging(debug: bool) -> None:
    (HERE / "logs").mkdir(exist_ok=True)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.DEBUG if debug else logging.INFO)
    for h in list(root.handlers):
        root.removeHandler(h)
    for h in (logging.StreamHandler(sys.stdout),
              logging.FileHandler(HERE / "logs" / "part3.log", mode="w", encoding="utf-8")):
        h.setFormatter(fmt)
        root.addHandler(h)
    for noisy in ("matplotlib", "PIL", "mlflow", "urllib3", "alembic", "git", "shap", "numba"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run Part 3 ML steps")
    ap.add_argument("--steps", nargs="+", choices=STEPS, default=STEPS)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args(argv)
    setup_logging(args.debug)

    import common
    common.ensure_dirs()
    try:
        df = common.load_features()
        if "train" in args.steps:
            import train_models
            train_models.run(df)
        if "unsupervised" in args.steps:
            import unsupervised
            unsupervised.run(df)
        if "deep" in args.steps:
            import deep_learning
            deep_learning.run(df)
        if "anomaly" in args.steps:
            import anomaly_detection
            anomaly_detection.run(df)
        if "recommend" in args.steps:
            from recommendation_system import recommender
            recommender.demo()
        if "monitor" in args.steps:
            from monitoring import monitor
            monitor.run(df)
        if "fairness" in args.steps:
            import fairness
            fairness.run(df)
    except (FileNotFoundError, ValueError, KeyError, OSError) as exc:
        logger.error("Part 3 run stopped: %s", exc, exc_info=True)
        return 1
    logger.info("Part 3 steps finished: %s", ", ".join(args.steps))
    return 0


if __name__ == "__main__":
    sys.exit(main())
