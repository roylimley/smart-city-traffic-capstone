"""Experiment tracking (Part 3 Tasks 4 and 6.2).

Uses MLflow when it is installed (`pip install mlflow`): runs are written to
part3_machine_learning/mlflow/mlruns and can be browsed with

    mlflow ui --backend-store-uri part3_machine_learning/mlflow/mlruns

If MLflow is not installed, the same parameters, metrics and model versions
are written to part3_machine_learning/mlflow/fallback_runs.json so the run is
still auditable, and a WARNING explains how to get real MLflow logs.
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from common import MLFLOW_DIR

logger = logging.getLogger(__name__)

try:
    import mlflow
    import mlflow.sklearn
    HAVE_MLFLOW = True
except ImportError:          # pragma: no cover - depends on environment
    mlflow = None
    HAVE_MLFLOW = False


class Tracker:
    def __init__(self, experiment: str):
        self.experiment = experiment
        self.fallback_file = MLFLOW_DIR / "fallback_runs.json"
        if HAVE_MLFLOW:
            uri = (MLFLOW_DIR / "mlruns").resolve().as_uri()
            mlflow.set_tracking_uri(uri)
            mlflow.set_experiment(experiment)
            logger.info("MLflow tracking enabled: experiment '%s' at %s", experiment, uri)
        else:
            logger.warning("MLflow is not installed; logging runs to %s instead. "
                           "Run 'pip install mlflow' and re-run to create real MLflow logs.",
                           self.fallback_file.name)

    @contextmanager
    def run(self, name: str):
        record = {"run_id": uuid.uuid4().hex[:16], "experiment": self.experiment, "run_name": name,
                  "start_time": time.strftime("%Y-%m-%d %H:%M:%S"), "params": {}, "metrics": {},
                  "tags": {}, "artifacts": []}
        if HAVE_MLFLOW:
            with mlflow.start_run(run_name=name) as active:
                record["run_id"] = active.info.run_id
                yield _RunHandle(record, live=True)
        else:
            yield _RunHandle(record, live=False)
        record["end_time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        self._append(record)
        logger.info("Tracked run '%s' (%s) with %d params and %d metrics",
                    name, record["run_id"], len(record["params"]), len(record["metrics"]))

    def _append(self, record: dict) -> None:
        runs = json.loads(self.fallback_file.read_text()) if self.fallback_file.exists() else []
        runs = [r for r in runs if not (r["experiment"] == record["experiment"]
                                        and r["run_name"] == record["run_name"])]
        runs.append(record)
        self.fallback_file.write_text(json.dumps(runs, indent=2, default=str))


class _RunHandle:
    def __init__(self, record: dict, live: bool):
        self.record, self.live = record, live

    def log_params(self, params: dict) -> None:
        clean = {k: (v if isinstance(v, (int, float, str, bool)) or v is None else str(v))
                 for k, v in params.items()}
        self.record["params"].update(clean)
        if self.live:
            mlflow.log_params({k: str(v)[:250] for k, v in clean.items()})

    def log_metrics(self, metrics: dict) -> None:
        clean = {k: float(v) for k, v in metrics.items()}
        self.record["metrics"].update(clean)
        if self.live:
            mlflow.log_metrics(clean)

    def set_tags(self, tags: dict) -> None:
        self.record["tags"].update({k: str(v) for k, v in tags.items()})
        if self.live:
            mlflow.set_tags(tags)

    def log_model(self, model, name: str, registered_name: str | None = None) -> None:
        self.record["artifacts"].append(f"model:{name}")
        if self.live:
            try:
                try:
                    mlflow.sklearn.log_model(model, name=name, registered_model_name=registered_name)
                except TypeError:  # older MLflow uses artifact_path
                    mlflow.sklearn.log_model(model, artifact_path=name,
                                             registered_model_name=registered_name)
            except Exception as exc:  # registry not available on some backends - keep the run
                logger.warning("Could not log/register model %s in MLflow (%s); "
                               "the joblib copy in models/ is still saved", name, exc)

    def log_artifact(self, path: Path) -> None:
        self.record["artifacts"].append(str(Path(path).name))
        if self.live:
            mlflow.log_artifact(str(path))
