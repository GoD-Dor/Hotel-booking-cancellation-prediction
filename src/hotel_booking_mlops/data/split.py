import hashlib
import json
import logging
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]

INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "hotel_bookings_features.csv"

OUTPUT_DIR = PROJECT_ROOT / "data" / "splits"
MANIFEST_PATH = OUTPUT_DIR / "split_manifest.json"

TARGET = "is_canceled"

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


def calculate_checksum(path: Path) -> str:
    """Calculate the SHA-256 checksum of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split_data():
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    logger = logging.getLogger(__name__)

    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Input dataset not found: {INPUT_PATH}")

    df = pd.read_csv(INPUT_PATH)

    required_columns = FEATURES + [
        TARGET,
        "arrival_date",
        "lead_time",
        "reservation_status_date",
    ]

    missing_columns = [col for col in required_columns if col not in df.columns]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    # Parse dates and calculate the original booking date.
    df["arrival_date"] = pd.to_datetime(
        df["arrival_date"],
        errors="raise",
    )
    df["reservation_status_date"] = pd.to_datetime(
        df["reservation_status_date"],
        errors="raise",
    )

    df["booking_date"] = df["arrival_date"] - pd.to_timedelta(df["lead_time"], unit="D")

    # Determine chronological boundaries without splitting
    # bookings made on the same date.
    daily_counts = df.groupby("booking_date").size().sort_index()

    cumulative_counts = daily_counts.cumsum()
    total_rows = len(df)

    validation_start = cumulative_counts[cumulative_counts >= total_rows * 0.70].index[
        0
    ]

    test_start = cumulative_counts[cumulative_counts >= total_rows * 0.85].index[0]

    # Define chronological groups.
    train_candidates = df[df["booking_date"] < validation_start].copy()

    validation = df[
        (df["booking_date"] >= validation_start) & (df["booking_date"] < test_start)
    ].copy()

    test = df[df["booking_date"] >= test_start].copy()

    # Keep only training labels known at the beginning
    # of the validation period.
    train = train_candidates[
        train_candidates["reservation_status_date"] <= validation_start
    ].copy()

    excluded_train_rows = len(train_candidates) - len(train)

    if train.empty or validation.empty or test.empty:
        raise ValueError("One or more data splits are empty.")

    # Ensure booking dates do not overlap between splits.
    train_dates = set(train["booking_date"])
    validation_dates = set(validation["booking_date"])
    test_dates = set(test["booking_date"])

    if train_dates & validation_dates:
        raise ValueError("Booking dates overlap between train and validation.")

    if validation_dates & test_dates:
        raise ValueError("Booking dates overlap between validation and test.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Model inputs: only approved feature columns.
    splits = {
        "X_train": train[FEATURES],
        "y_train": train[TARGET],
        "X_val": validation[FEATURES],
        "y_val": validation[TARGET],
        "X_test": test[FEATURES],
        "y_test": test[TARGET],
    }

    for name, data in splits.items():
        data.to_csv(
            OUTPUT_DIR / f"{name}.csv",
            index=False,
        )

    manifest = {
        "input_dataset": str(INPUT_PATH.relative_to(PROJECT_ROOT)),
        "dataset_sha256": calculate_checksum(INPUT_PATH),
        "target": TARGET,
        "features": FEATURES,
        "split_method": "chronological_by_booking_date",
        "booking_date_definition": ("arrival_date - lead_time"),
        "label_availability": {
            "date_column": "reservation_status_date",
            "training_rule": ("reservation_status_date <= validation_start"),
            "training_label_cutoff": str(validation_start.date()),
        },
        "boundaries": {
            "train_end_exclusive": str(validation_start.date()),
            "validation_start_inclusive": str(validation_start.date()),
            "validation_end_exclusive": str(test_start.date()),
            "test_start_inclusive": str(test_start.date()),
        },
        "split_sizes": {
            "train_candidates_before_label_filter": len(train_candidates),
            "train": len(train),
            "excluded_unresolved_train": excluded_train_rows,
            "validation": len(validation),
            "test": len(test),
        },
        "booking_date_ranges": {
            "train": {
                "min": str(train["booking_date"].min().date()),
                "max": str(train["booking_date"].max().date()),
            },
            "validation": {
                "min": str(validation["booking_date"].min().date()),
                "max": str(validation["booking_date"].max().date()),
            },
            "test": {
                "min": str(test["booking_date"].min().date()),
                "max": str(test["booking_date"].max().date()),
            },
        },
        "target_distribution": {
            "train": train[TARGET].value_counts(normalize=True).to_dict(),
            "validation": validation[TARGET].value_counts(normalize=True).to_dict(),
            "test": test[TARGET].value_counts(normalize=True).to_dict(),
        },
    }

    with open(
        MANIFEST_PATH,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(manifest, file, indent=4)

    logger.info("Chronological data splitting completed.")
    logger.info("Training set: %s", len(train))
    logger.info("Excluded unresolved training rows: %s", excluded_train_rows)
    logger.info("Validation set: %s", len(validation))
    logger.info("Test set: %s", len(test))
    logger.info("Dataset SHA-256: %s", manifest["dataset_sha256"])
    logger.info("Split files saved to: %s", OUTPUT_DIR)
    logger.info("Manifest saved to: %s", MANIFEST_PATH)


if __name__ == "__main__":
    split_data()
