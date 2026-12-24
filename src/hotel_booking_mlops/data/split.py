
import json
import logging
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[3]

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "hotel_bookings_features.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "splits"
MANIFEST_PATH = OUTPUT_DIR / "split_manifest.json"

TARGET = "is_canceled"
RANDOM_STATE = 42

FEATURES = [
    "hotel",
    "lead_time",
    "arrival_date_year",
    "arrival_date_month",
    "arrival_date_week_number",
    "arrival_date_day_of_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "total_guests",
    "total_nights",
    "has_weekend_stay",
    "has_weekday_stay",
    "is_family",
    "lead_time_category",
    "country",
    "is_repeated_guest",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "meal",
    "market_segment",
    "distribution_channel",
    "reserved_room_type",
    "deposit_type",
    "customer_type",
    "required_car_parking_spaces",
]


def split_data():
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_PATH}"
        )

    df = pd.read_csv(INPUT_PATH)

    if TARGET not in df.columns:
        raise ValueError(f"Target column '{TARGET}' is missing.")

    missing_features = [
        col for col in FEATURES if col not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing features: {missing_features}"
        )

    X = df[FEATURES].copy()
    y = df[TARGET].copy()

    # 70% training, 30% temporary
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # Split the temporary set into 15% validation and 15% test
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=y_temp,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    splits = {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
    }

    for name, data in splits.items():
        data.to_csv(OUTPUT_DIR / f"{name}.csv", index=False)

    manifest = {
        "input_dataset": str(
            INPUT_PATH.relative_to(PROJECT_ROOT)
        ),
        "random_state": RANDOM_STATE,
        "target": TARGET,
        "features": FEATURES,
        "split_sizes": {
            "train": len(X_train),
            "validation": len(X_val),
            "test": len(X_test),
        },
        "target_distribution": {
            "train": y_train.value_counts(normalize=True).to_dict(),
            "validation": y_val.value_counts(normalize=True).to_dict(),
            "test": y_test.value_counts(normalize=True).to_dict(),
        },
    }

    with open(MANIFEST_PATH, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4)

    logger = logging.getLogger(__name__)

    logger.info("Data splitting completed.")
    logger.info("Training set: %s", X_train.shape)
    logger.info("Validation set: %s", X_val.shape)
    logger.info("Test set: %s", X_test.shape)
    logger.info("Split files saved to: %s", OUTPUT_DIR)


if __name__ == "__main__":
    split_data()
