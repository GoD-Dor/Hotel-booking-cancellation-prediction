import json
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature

NAME = "hotel-cancellation"

pipeline = joblib.load("models/model.joblib")
report = json.loads(Path("reports/test_metrics.json").read_text())
threshold = report["threshold"]

# An invented booking, used to compare results
booking = {
    "hotel": "City Hotel",
    "lead_time": 120,
    "arrival_date_year": 2017,
    "arrival_date_month": "July",
    "arrival_date_week_number": 28,
    "arrival_date_day_of_month": 15,
    "stays_in_weekend_nights": 2,
    "stays_in_week_nights": 3,
    "adults": 2,
    "children": 1.0,
    "babies": 0,
    "country": "PRT",
    "is_repeated_guest": 0,
    "previous_cancellations": 0,
    "previous_bookings_not_canceled": 0,
    "meal": "BB",
    "market_segment": "Online TA",
    "distribution_channel": "TA/TO",
    "reserved_room_type": "A",
    "deposit_type": "No Deposit",
    "customer_type": "Transient",
    "required_car_parking_spaces": 0,
}
fixture = pd.DataFrame([booking])
expected = float(pipeline.predict_proba(fixture)[0, 1])

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment(NAME)
with mlflow.start_run(run_name="release") as run:
    mlflow.log_param("threshold", threshold)
    info = mlflow.sklearn.log_model(
        pipeline,
        name="model",
        serialization_format="cloudpickle",
        code_paths=["src/hotel_booking_mlops"],
        input_example=fixture,
        signature=infer_signature(fixture, pipeline.predict_proba(fixture)),
        pyfunc_predict_fn="predict_proba",
        registered_model_name=NAME,
    )
version = info.registered_model_version

# Reload the registered version and compare
loaded = mlflow.sklearn.load_model(f"models:/{NAME}/{version}")
reloaded = float(loaded.predict_proba(fixture)[0, 1])
assert np.isclose(expected, reloaded, atol=1e-6), "Reloaded model differs"

mlflow.artifacts.download_artifacts(
    artifact_uri=f"models:/{NAME}/{version}", dst_path="release/model"
)

manifest = {
    "model_name": NAME,
    "model_version": str(version),
    "run_id": run.info.run_id,
    "threshold": threshold,
    "decision_rule": "canceled if probability >= threshold",
    "positive_class": 1,
    "input_fields": list(booking),
    "previous_version": None,
    "fixture": {
        "input": booking,
        "probability": expected,
        "class": int(expected >= threshold),
        "tolerance": 1e-6,
    },
}
Path("release_manifest.json").write_text(json.dumps(manifest, indent=2))
print("version:", version)
print("probability:", expected, "reloaded:", reloaded)
