
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse import save_npz
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[3]

SPLIT_DIR = PROJECT_ROOT / "data" / "splits"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "model_ready"
MODEL_DIR = PROJECT_ROOT / "models"

PREPROCESSOR_PATH = MODEL_DIR / "preprocessor.joblib"
logger = logging.getLogger(__name__)

def load_splits():
    """Load train, validation and test datasets."""

    splits = {}

    for name in ["train", "val", "test"]:
        X = pd.read_csv(SPLIT_DIR / f"X_{name}.csv")
        y = pd.read_csv(SPLIT_DIR / f"y_{name}.csv").squeeze("columns")

        if len(X) != len(y):
            raise ValueError(f"X and y sizes do not match for {name}.")

        splits[name] = (X, y)

    return splits


def build_preprocessor(X_train):
    """Build numerical and categorical preprocessing pipelines."""

    numerical_features = X_train.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = [
    col for col in X_train.columns
    if not pd.api.types.is_numeric_dtype(X_train[col])
       ]

    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, numerical_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )

    return preprocessor, numerical_features, categorical_features


def preprocess_data():
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    splits = load_splits()

    X_train, _ = splits["train"]
    preprocessor, numerical_features, categorical_features = (
        build_preprocessor(X_train)
    )

    logger.info("Numerical features: %s", len(numerical_features))
    logger.info("Categorical features: %s", len(categorical_features))

    # Fit ONLY on training data.
    X_train_processed = preprocessor.fit_transform(X_train)

    # Transform validation and test without fitting again.
    X_val_processed = preprocessor.transform(splits["val"][0])
    X_test_processed = preprocessor.transform(splits["test"][0])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    transformed_data = {
        "train": X_train_processed,
        "val": X_val_processed,
        "test": X_test_processed,
    }

    for name, matrix in transformed_data.items():
        matrix = sparse.csr_matrix(matrix)

        if not np.isfinite(matrix.data).all():
            raise ValueError(
                f"Non-finite values detected in {name}."
            )

        save_npz(
            OUTPUT_DIR / f"X_{name}_processed.npz",
            matrix,
        )

        logger.info(
            "%s processed shape: %s",
            name,
            matrix.shape,
        )

    # Save the fitted preprocessing pipeline.
    joblib.dump(preprocessor, PREPROCESSOR_PATH)

    # Save transformed feature names.
    feature_names = preprocessor.get_feature_names_out().tolist()

    with open(
        OUTPUT_DIR / "feature_names.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(feature_names, file, indent=4)

    logger.info("Preprocessing completed successfully.")
    logger.info("Total transformed features: %s", len(feature_names))
    logger.info("Preprocessor saved to: %s", PREPROCESSOR_PATH)
    logger.info("Processed data saved to: %s", OUTPUT_DIR)


if __name__ == "__main__":
    preprocess_data()
