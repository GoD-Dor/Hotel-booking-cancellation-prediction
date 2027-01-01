import json
from pathlib import Path

import pandas as pd

from hotel_booking_mlops.models.pipeline import add_features, decide

MANIFEST = json.loads(Path("release_manifest.json").read_text())


def test_decision_at_threshold():
    threshold = MANIFEST["threshold"]
    assert decide(threshold, threshold) == 1
    assert decide(threshold - 0.001, threshold) == 0


def test_arrival_year_is_not_a_model_input():
    booking = pd.DataFrame([MANIFEST["fixture"]["input"]])
    assert "arrival_date_year" not in add_features(booking).columns
