import hashlib
import json
import logging
import subprocess
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from hotel_booking_mlops.features.preprocess import build_preprocessor
from hotel_booking_mlops.models.pipeline import add_features

logging.disable(logging.INFO)
report_file = Path("reports/test_metrics.json")
if report_file.exists():
    raise SystemExit("The test set was already used. See reports/test_metrics.json")


def load(name):
    X = pd.read_csv(f"data/splits/X_{name}.csv")
    y = pd.read_csv(f"data/splits/y_{name}.csv").squeeze("columns")
    return X, y


X_train, y_train = load("train")
X_val, y_val = load("val")
X_test, y_test = load("test")

pipeline = Pipeline(
    [
        ("features", FunctionTransformer(add_features)),
        ("preprocess", build_preprocessor(add_features(X_train))[0]),
        ("model", GradientBoostingClassifier(random_state=42)),
    ]
)
pipeline.fit(X_train, y_train)

# Threshold: chosen on validation only, then frozen
precision, recall, thresholds = precision_recall_curve(
    y_val, pipeline.predict_proba(X_val)[:, 1]
)
f1 = 2 * precision * recall / (precision + recall + 1e-12)
threshold = float(thresholds[int(np.argmax(f1[:-1]))])

probability = pipeline.predict_proba(X_test)[:, 1]
predicted = (probability >= threshold).astype(int)


def scores(rows):
    y, p, d = y_test[rows], probability[rows], predicted[rows]
    tn, fp, fn, tp = confusion_matrix(y, d, labels=[0, 1]).ravel()
    return {
        "bookings": int(rows.sum()),
        "average_precision": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "precision": float(precision_score(y, d, zero_division=0)),
        "recall": float(recall_score(y, d, zero_division=0)),
        "f1": float(f1_score(y, d, zero_division=0)),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }


report = {
    "model": "gradient_boosting",
    "threshold": threshold,
    "all": scores(np.ones(len(y_test), dtype=bool)),
}
for hotel in sorted(X_test["hotel"].unique()):
    report[hotel] = scores((X_test["hotel"] == hotel).to_numpy())

Path("models").mkdir(exist_ok=True)
joblib.dump(pipeline, "models/model.joblib")
report_file.write_text(json.dumps(report, indent=2))

data = Path("data/processed/hotel_bookings_features.csv").read_bytes()
commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("hotel-cancellation")
with mlflow.start_run(run_name="final_test"):
    mlflow.log_params(
        {
            "model": "gradient_boosting",
            "threshold": threshold,
            "data_sha256": hashlib.sha256(data).hexdigest(),
            "git_commit": commit,
        }
    )
    mlflow.log_metrics({f"test_{k}": v for k, v in report["all"].items()})
    mlflow.log_dict(report, "test_metrics.json")
    mlflow.log_artifact("data/splits/split_manifest.json")

print(json.dumps(report, indent=2))
