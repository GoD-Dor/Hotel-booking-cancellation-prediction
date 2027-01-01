import json
import os
from pathlib import Path

import mlflow.sklearn
import pandas as pd
from mlflow.exceptions import MlflowException


class ModelService:
    def __init__(self, manifest_path: str | None = None, model_dir: str | None = None):
        self.manifest_path = Path(
            manifest_path or os.getenv("MANIFEST_PATH", "release_manifest.json")
        )
        self.model_dir = Path(model_dir or os.getenv("MODEL_DIR", "release/model"))
        self.manifest: dict = {}
        self.model = None
        self.is_ready: bool = False
        self.load_error: str | None = None

    def load(self) -> None:
        try:
            if not self.manifest_path.exists():
                raise FileNotFoundError(f"Manifest not found at {self.manifest_path}")
            self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))

            mlmodel_files = list(self.model_dir.rglob("MLmodel"))
            if not mlmodel_files:
                raise FileNotFoundError(f"No MLmodel found under {self.model_dir}")

            self.model = mlflow.sklearn.load_model(str(mlmodel_files[0].parent))
            self.is_ready = True
            self.load_error = None
        except (OSError, ValueError, MlflowException) as exc:
            self.model = None
            self.is_ready = False
            self.load_error = str(exc)

    @property
    def threshold(self) -> float:
        return float(self.manifest.get("threshold", 0.5))

    @property
    def model_version(self) -> str:
        return str(self.manifest.get("model_version", "unknown"))

    def predict(self, payload: dict) -> dict:
        if not self.is_ready or self.model is None:
            raise RuntimeError(self.load_error or "Model is not loaded")

        record = dict(payload)
        if record.get("children") is None:
            record["children"] = 0.0
        else:
            record["children"] = float(record["children"])
        if record.get("country") is None:
            record["country"] = "PRT"

        input_fields = self.manifest.get("input_fields", list(record.keys()))
        df = pd.DataFrame([{k: record[k] for k in input_fields}])
        prob = float(self.model.predict_proba(df)[0, 1])
        pred_class = 1 if prob >= self.threshold else 0

        return {
            "cancellation_probability": prob,
            "predicted_class": pred_class,
            "threshold": round(self.threshold, 3),
            "model_version": self.model_version,
        }
