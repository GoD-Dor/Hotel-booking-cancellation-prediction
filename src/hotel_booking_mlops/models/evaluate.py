import mlflow
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from hotel_booking_mlops.features.preprocess import build_preprocessor
from hotel_booking_mlops.models.pipeline import add_features

X_train = pd.read_csv("data/splits/X_train.csv")
y_train = pd.read_csv("data/splits/y_train.csv").squeeze("columns")
X_val = pd.read_csv("data/splits/X_val.csv")
y_val = pd.read_csv("data/splits/y_val.csv").squeeze("columns")

models = {
    "random_forest": RandomForestClassifier(
        n_estimators=200, min_samples_leaf=5, random_state=42, n_jobs=-1
    ),
    "logistic_regression": LogisticRegression(max_iter=2000, random_state=42),
    "gradient_boosting": GradientBoostingClassifier(random_state=42),
}
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("hotel-cancellation")
results = []

for name, model in models.items():
    pipeline = Pipeline(
        [
            ("features", FunctionTransformer(add_features)),
            ("preprocess", build_preprocessor(add_features(X_train))[0]),
            ("model", model),
        ]
    )
    pipeline.fit(X_train, y_train)
    probability = pipeline.predict_proba(X_val)[:, 1]

    precision, recall, thresholds = precision_recall_curve(y_val, probability)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    best = int(np.argmax(f1[:-1]))
    result = {
        "threshold": float(thresholds[best]),
        "precision": float(precision[best]),
        "recall": float(recall[best]),
        "f1": float(f1[best]),
        "flagged_share": float((probability >= thresholds[best]).mean()),
    }
    with mlflow.start_run(run_name=f"threshold_{name}"):
        mlflow.log_param("model", name)
        mlflow.log_metrics(result)
    results.append((name, result))

print("cancel rate train:", round(y_train.mean(), 3))
print("cancel rate validation:", round(y_val.mean(), 3))
for name, result in results:
    print(name, {key: round(value, 3) for key, value in result.items()})
