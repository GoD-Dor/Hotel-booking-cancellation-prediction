import json

import numpy as np
import pandas as pd

from hotel_booking_mlops.data import split as split_module
from hotel_booking_mlops.data.clean import clean_data
from hotel_booking_mlops.features.preprocess import build_preprocessor


def create_split_dataset():
    """Create a small dataset with chronological booking dates."""

    rows = []

    for day in pd.date_range("2020-01-01", periods=20, freq="D"):
        for _ in range(5):
            arrival_date = day + pd.Timedelta(days=1)

            rows.append(
                {
                    "hotel": "Resort Hotel",
                    "lead_time": 1,
                    "arrival_date_year": arrival_date.year,
                    "arrival_date_month": arrival_date.strftime("%B"),
                    "arrival_date_week_number": int(arrival_date.isocalendar().week),
                    "arrival_date_day_of_month": arrival_date.day,
                    "stays_in_weekend_nights": 1,
                    "stays_in_week_nights": 2,
                    "adults": 2,
                    "children": np.nan,
                    "babies": 0,
                    "total_guests": 2,
                    "total_nights": 3,
                    "has_weekend_stay": 1,
                    "has_weekday_stay": 1,
                    "is_family": 0,
                    "lead_time_category": "Short",
                    "country": "PRT",
                    "is_repeated_guest": 0,
                    "previous_cancellations": 0,
                    "previous_bookings_not_canceled": 0,
                    "meal": "BB",
                    "market_segment": "Direct",
                    "distribution_channel": "Direct",
                    "reserved_room_type": "A",
                    "deposit_type": "No Deposit",
                    "customer_type": "Transient",
                    "required_car_parking_spaces": 0,
                    "is_canceled": 0,
                    "arrival_date": arrival_date,
                    "reservation_status_date": day,
                }
            )

    return pd.DataFrame(rows)


def test_chronological_split(tmp_path, monkeypatch):
    """Check chronological boundaries and booking-date separation."""

    input_path = tmp_path / "features.csv"
    output_dir = tmp_path / "splits"

    create_split_dataset().to_csv(input_path, index=False)

    monkeypatch.setattr(split_module, "INPUT_PATH", input_path)
    monkeypatch.setattr(split_module, "OUTPUT_DIR", output_dir)
    monkeypatch.setattr(
        split_module,
        "MANIFEST_PATH",
        output_dir / "split_manifest.json",
    )
    monkeypatch.setattr(
        split_module,
        "PROJECT_ROOT",
        tmp_path,
    )

    split_module.split_data()

    manifest = json.loads(
        (output_dir / "split_manifest.json").read_text(encoding="utf-8")
    )

    assert manifest["split_method"] == "chronological_by_booking_date"

    train = pd.read_csv(output_dir / "X_train.csv")
    val = pd.read_csv(output_dir / "X_val.csv")
    test = pd.read_csv(output_dir / "X_test.csv")

    def booking_dates(data):
        arrival = pd.to_datetime(
            data["arrival_date_year"].astype(str)
            + "-"
            + data["arrival_date_month"]
            + "-"
            + data["arrival_date_day_of_month"].astype(str),
            format="%Y-%B-%d",
        )

        return arrival - pd.to_timedelta(data["lead_time"], unit="D")

    train_dates = set(booking_dates(train))
    val_dates = set(booking_dates(val))
    test_dates = set(booking_dates(test))

    assert train_dates.isdisjoint(val_dates)
    assert train_dates.isdisjoint(test_dates)
    assert val_dates.isdisjoint(test_dates)

    assert max(train_dates) < min(val_dates)
    assert max(val_dates) < min(test_dates)

    assert manifest["split_sizes"]["train"] == len(train)
    assert manifest["split_sizes"]["validation"] == len(val)
    assert manifest["split_sizes"]["test"] == len(test)


def test_preprocessor_handles_missing_values():
    """Check that numerical and categorical missing values are imputed."""

    X_train = pd.DataFrame(
        {
            "lead_time": [10, np.nan, 30, 40],
            "country": ["PRT", "GBR", np.nan, "FRA"],
        }
    )

    preprocessor, _, _ = build_preprocessor(X_train)

    transformed = preprocessor.fit_transform(X_train)

    assert np.isfinite(transformed.data).all()
    assert transformed.shape[0] == len(X_train)


def test_no_target_leakage_in_features():
    """Check that outcome-related columns are not model inputs."""

    leakage_columns = {
        "is_canceled",
        "reservation_status",
        "reservation_status_date",
    }

    assert leakage_columns.isdisjoint(split_module.FEATURES)


def test_preprocessor_handles_new_categories():
    """Check that unseen categories do not break transformation."""

    X_train = pd.DataFrame(
        {
            "lead_time": [10, 20, 30],
            "country": ["PRT", "GBR", "FRA"],
        }
    )

    X_new = pd.DataFrame(
        {
            "lead_time": [15],
            "country": ["NEW_COUNTRY"],
        }
    )

    preprocessor, _, _ = build_preprocessor(X_train)

    preprocessor.fit(X_train)
    transformed = preprocessor.transform(X_new)

    assert transformed.shape[0] == 1
    assert np.isfinite(transformed.data).all()


def test_clean_data_preserves_and_flags_exact_duplicates():
    source = pd.DataFrame(
        {
            "children": [0.0, 0.0, 0.0],
            "adr": [100.0, 100.0, 150.0],
            "country": ["PRT", "PRT", "FRA"],
            "agent": [1.0, 1.0, 2.0],
            "company": [None, None, None],
        }
    )

    cleaned, report = clean_data(source)

    # All observations must be preserved.
    assert len(cleaned) == 3

    # The two identical rows must be flagged.
    assert cleaned["possible_duplicate"].tolist() == [
        True,
        True,
        False,
    ]

    duplicate_analysis = report["operations"]["duplicate_analysis"]

    assert duplicate_analysis["duplicate_groups"] == 1
    assert duplicate_analysis["rows_in_duplicate_groups"] == 2
    assert duplicate_analysis["extra_occurrences"] == 1
    assert duplicate_analysis["rows_removed"] == 0
    assert duplicate_analysis["duplicate_rows_percentage"] == 66.67
