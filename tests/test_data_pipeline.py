import json

import numpy as np
import pandas as pd

from hotel_booking_mlops.data import split as split_module
from hotel_booking_mlops.data.clean import clean_data
from hotel_booking_mlops.data.validate import validate_data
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
    monkeypatch.setattr(split_module, "PROJECT_ROOT", tmp_path)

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
    """Check that exact duplicates are preserved and flagged."""

    source = pd.DataFrame(
        {
            "hotel": ["Resort Hotel", "Resort Hotel", "City Hotel"],
            "is_canceled": [0, 0, 1],
            "lead_time": [10, 10, 20],
            "children": [0.0, 0.0, 0.0],
            "adr": [100.0, 100.0, 150.0],
            "country": ["PRT", "PRT", "FRA"],
            "agent": [1.0, 1.0, 2.0],
            "company": [None, None, None],
        }
    )

    cleaned, report = clean_data(source)

    assert len(cleaned) == 3
    assert cleaned["possible_duplicate"].tolist() == [True, True, False]

    duplicate_analysis = report["operations"]["duplicate_analysis"]

    assert duplicate_analysis["duplicate_groups"] == 1
    assert duplicate_analysis["rows_in_duplicate_groups"] == 2
    assert duplicate_analysis["extra_occurrences"] == 1
    assert duplicate_analysis["rows_removed"] == 0
    assert duplicate_analysis["policy"] == "preserve_and_flag"


def test_validate_data_detects_missing_required_columns():
    """Check that missing required columns cause validation failure."""

    df = pd.DataFrame({"hotel": ["Resort Hotel"]})

    report = validate_data(df)

    assert report["status"] == "FAILED"
    assert any("Missing required columns" in error for error in report["errors"])
    assert "reservation_status_date" in str(report["errors"])


def test_validate_data_detects_invalid_target_values():
    """Check that invalid target values are detected."""

    df = pd.DataFrame(
        {
            "is_canceled": [0, 1, 2],
        }
    )

    report = validate_data(df)

    assert report["status"] == "FAILED"
    assert any("is_canceled" in error for error in report["errors"])


def test_validate_data_detects_negative_lead_time():
    """Check that negative lead_time values are detected."""

    df = pd.DataFrame(
        {
            "lead_time": [10, 20, -5],
        }
    )

    report = validate_data(df)

    assert report["status"] == "FAILED"
    assert any("lead_time" in error for error in report["errors"])


def test_validate_data_detects_unexpected_numeric_types():
    """Check that non-numeric values in numeric columns are detected."""

    df = pd.DataFrame(
        {
            "lead_time": [10, 20, "ten"],
        }
    )

    report = validate_data(df)

    assert report["status"] == "FAILED"
    assert report["type_checks"]["lead_time"]["invalid_count"] == 1
    assert any("lead_time" in error for error in report["errors"])


def test_validate_data_reports_row_issues_for_invalid_values():
    """Check that invalid values are associated with row-level reasons."""

    df = pd.DataFrame(
        {
            "is_canceled": [0, 1, 2],
            "lead_time": [10, 20, -5],
        }
    )

    report = validate_data(df)

    assert report["status"] == "FAILED"

    row_issues = report["row_issues"]

    assert any(
        issue["column"] == "is_canceled" and str(issue["value"]) == "2"
        for issue in row_issues
    )

    assert any(
        issue["column"] == "lead_time" and str(issue["value"]) == "-5"
        for issue in row_issues
    )


def test_validate_data_reports_missing_required_values():
    """Check that missing required values are reported with row details."""

    df = pd.DataFrame(
        {
            "hotel": ["Resort Hotel", None],
        }
    )

    report = validate_data(df)

    assert report["status"] == "FAILED"

    assert any(
        issue["column"] == "hotel"
        and issue["row_index"] == "1"
        and issue["reason"] == "Missing value in required column"
        for issue in report["row_issues"]
    )


def test_validate_data_reports_invalid_categories():
    """Check that invalid categories are reported with row details."""

    df = pd.DataFrame(
        {
            "hotel": ["Resort Hotel", "Invalid Hotel"],
        }
    )

    report = validate_data(df)

    assert report["status"] == "FAILED"

    assert any(
        issue["column"] == "hotel"
        and issue["row_index"] == "1"
        and issue["reason"] == "Unexpected categorical value"
        for issue in report["row_issues"]
    )


def test_validate_data_reports_invalid_dates():
    """Check that invalid dates are reported with row details."""

    df = pd.DataFrame(
        {
            "reservation_status_date": [
                "2017-01-01",
                "invalid-date",
            ],
        }
    )

    report = validate_data(df)

    assert report["status"] == "FAILED"
    assert report["invalid_dates"] == 1

    assert any(
        issue["column"] == "reservation_status_date"
        and issue["row_index"] == "1"
        and issue["reason"] == "Invalid reservation status date"
        for issue in report["row_issues"]
    )
