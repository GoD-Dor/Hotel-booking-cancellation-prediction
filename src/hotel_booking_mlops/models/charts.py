import json
import logging
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    average_precision_score,
    f1_score,
    precision_recall_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.tree import DecisionTreeClassifier

from hotel_booking_mlops.features.preprocess import build_preprocessor
from hotel_booking_mlops.models.pipeline import add_features

logging.disable(logging.INFO)
X_train = pd.read_csv("data/splits/X_train.csv")
y_train = pd.read_csv("data/splits/y_train.csv").squeeze("columns")
X_val = pd.read_csv("data/splits/X_val.csv")
y_val = pd.read_csv("data/splits/y_val.csv").squeeze("columns")
split = json.loads(Path("data/splits/split_manifest.json").read_text())

models = {
    "dummy": DummyClassifier(strategy="most_frequent"),
    "logistic_regression": LogisticRegression(max_iter=2000, random_state=42),
    "decision_tree": DecisionTreeClassifier(
        max_depth=10, min_samples_leaf=50, random_state=42
    ),
    "random_forest": RandomForestClassifier(
        n_estimators=200, min_samples_leaf=5, random_state=42, n_jobs=-1
    ),
    "gradient_boosting": GradientBoostingClassifier(random_state=42),
}
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("hotel-cancellation")

for name, model in models.items():
    pipeline = Pipeline(
        [
            ("features", FunctionTransformer(add_features)),
            ("preprocess", build_preprocessor(add_features(X_train))[0]),
            ("model", model),
        ]
    )
    start = time.perf_counter()
    pipeline.fit(X_train, y_train)
    seconds = time.perf_counter() - start
    probability = pipeline.predict_proba(X_val)[:, 1]

    threshold = 0.5
    if name != "dummy":
        precision, recall, thresholds = precision_recall_curve(y_val, probability)
        f1 = 2 * precision * recall / (precision + recall + 1e-12)
        threshold = float(thresholds[int(np.argmax(f1[:-1]))])
    predicted = (probability >= threshold).astype(int)

    with mlflow.start_run(run_name=f"report_{name}"):
        mlflow.log_params({"model": name, "threshold": threshold, **model.get_params()})
        mlflow.log_metrics(
            {
                "average_precision": average_precision_score(y_val, probability),
                "f1": f1_score(y_val, predicted, zero_division=0),
                "training_seconds": seconds,
            }
        )
        chart = ConfusionMatrixDisplay.from_predictions(
            y_val, predicted, display_labels=["not canceled", "canceled"]
        )
        mlflow.log_figure(chart.figure_, "confusion_matrix.png")
        curve = PrecisionRecallDisplay.from_predictions(y_val, probability, name=name)
        mlflow.log_figure(curve.figure_, "precision_recall_curve.png")
        mlflow.log_dict(split, "split_manifest.json")
        plt.close("all")
    print("logged", name, round(seconds, 1), "seconds")
