import os
from typing import Any, Dict, Optional

import mlflow
import mlflow.sklearn

def setup_mlflow(tracking_uri: Optional[str] = None, experiment_name: str = "multimodal-trading") -> str:
    """Configure MLflow and return experiment_id.

    By default this uses a local ./mlruns folder (file-based store).
    You can set MLFLOW_TRACKING_URI or pass tracking_uri to log to a server.
    """
    if tracking_uri is None:
        tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    exp = mlflow.get_experiment_by_name(experiment_name)
    return exp.experiment_id if exp else ""

def log_dict_as_params(d: Dict[str, Any], prefix: str = "") -> None:
    for k, v in d.items():
        key = f"{prefix}{k}"
        # MLflow params must be strings
        try:
            mlflow.log_param(key, v if isinstance(v, str) else str(v))
        except Exception:
            mlflow.log_param(key, str(v))

def log_metrics_safe(d: Dict[str, Any], prefix: str = "") -> None:
    for k, v in d.items():
        if v is None:
            continue
        try:
            mlflow.log_metric(f"{prefix}{k}", float(v))
        except Exception:
            # skip non-numeric metrics
            continue

def log_artifact_if_exists(path: str, artifact_path: Optional[str] = None) -> None:
    if path and os.path.exists(path):
        mlflow.log_artifact(path, artifact_path= artifact_path)
