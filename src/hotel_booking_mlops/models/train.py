import hashlib
import subprocess
from pathlib import Path

import mlflow
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.tree import DecisionTreeClassifier

from hotel_booking_mlops.features.preprocess import build_preprocessor
from hotel_booking_mlops.models.pipeline import add_features

X_train = pd.read_csv("data/splits/X_train.csv")
y_train = pd.read_csv("data/splits/y_train.csv").squeeze("columns")
X_val = pd.read_csv("data/splits/X_val.csv")
y_val = pd.read_csv("data/splits/y_val.csv").squeeze("columns")

# Which data and which code produced the results
data_file = Path("data/processed/hotel_bookings_features.csv")
data_sha256 = hashlib.sha256(data_file.read_bytes()).hexdigest()
git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()

models = {
    "decision_tree": DecisionTreeClassifier(
        max_depth=10, min_samples_leaf=50, random_state=42
    ),
    "gradient_boosting": GradientBoostingClassifier(random_state=42),
    "random_forest": RandomForestClassifier(
        n_estimators=200, min_samples_leaf=5, random_state=42, n_jobs=-1
    ),
    "dummy": DummyClassifier(strategy="most_frequent"),
    "logistic_regression": LogisticRegression(max_iter=2000, random_state=42),
}

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("hotel-cancellation")

for name, model in models.items():
    with mlflow.start_run(run_name=name):
        pipeline = Pipeline(
            [
                ("features", FunctionTransformer(add_features)),
                ("preprocess", build_preprocessor(add_features(X_train))[0]),
                ("model", model),
            ]
        )
        pipeline.fit(X_train, y_train)  # learns from train only

        predicted = pipeline.predict(X_val)
        probability = pipeline.predict_proba(X_val)[:, 1]
        metrics = {
            "average_precision": average_precision_score(y_val, probability),
            "roc_auc": roc_auc_score(y_val, probability),
            "precision": precision_score(y_val, predicted, zero_division=0),
            "recall": recall_score(y_val, predicted, zero_division=0),
            "f1": f1_score(y_val, predicted, zero_division=0),
        }
        mlflow.log_params(
            {"model": name, "data_sha256": data_sha256, "git_commit": git_commit}
        )
        mlflow.log_metrics(metrics)
        print(name, metrics)
