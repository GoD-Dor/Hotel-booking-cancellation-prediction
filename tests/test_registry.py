import json
from pathlib import Path

import mlflow
import pandas as pd
import pytest

MANIFEST = json.loads(Path("release_manifest.json").read_text())
FIXTURE = MANIFEST["fixture"]


@pytest.fixture(scope="module")
def model():
    files = list(Path("release/model").rglob("MLmodel"))
    if not files:
        pytest.skip("No exported model in release/model")
    return mlflow.sklearn.load_model(str(files[0].parent))


def test_reloaded_model_matches_fixture(model):
    booking = pd.DataFrame([FIXTURE["input"]])
    probability = model.predict_proba(booking)[0, 1]
    assert probability == pytest.approx(
        FIXTURE["probability"], abs=FIXTURE["tolerance"]
    )


def test_unseen_category(model):
    booking = pd.DataFrame([{**FIXTURE["input"], "meal": "NEW_MEAL"}])
    assert 0 <= model.predict_proba(booking)[0, 1] <= 1
