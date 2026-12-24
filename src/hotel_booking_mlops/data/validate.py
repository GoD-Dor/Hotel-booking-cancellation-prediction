
import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from hotel_booking_mlops.data.ingest import (
    DEFAULT_INPUT,
    ingest_data,
)

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_OUTPUT = (
    PROJECT_ROOT / "reports" / "data_validation.json"
)

REQUIRED_COLUMNS = [
    "hotel",
    "is_canceled",
    "lead_time",
    "arrival_date_year",
    "arrival_date_month",
    "arrival_date_day_of_month",
    "adults",
    "reservation_status",
    "reservation_status_date",
]

NON_NEGATIVE_COLUMNS = [
    "lead_time",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "booking_changes",
    "days_in_waiting_list",
    "required_car_parking_spaces",
    "total_of_special_requests",
]

VALID_MONTHS = [
    "January", "February", "March", "April",
    "May", "June", "July", "August",
    "September", "October", "November", "December",
]

VALID_HOTELS = [
    "City Hotel",
    "Resort Hotel",
]

VALID_RESERVATION_STATUSES = [
    "Canceled",
    "Check-Out",
    "No-Show",
]


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)


# ============================================================
# VALIDATION
# ============================================================

def validate_data(df: pd.DataFrame) -> dict:
    """Validate the quality and consistency of the dataset."""

    errors = []
    warnings = []

    logger.info("Starting data validation...")

    # --------------------------------------------------------
    # 1. Dataset dimensions
    # --------------------------------------------------------

    rows, columns = df.shape

    logger.info(
        "Dataset dimensions: %s rows, %s columns",
        rows,
        columns,
    )

    # --------------------------------------------------------
    # 2. Missing values
    # --------------------------------------------------------

    missing_values = df.isnull().sum()

    missing_report = {
        column: int(count)
        for column, count in missing_values.items()
        if count > 0
    }

    logger.info(
        "Total missing values: %s",
        int(missing_values.sum()),
    )

    missing_required = [
        column
        for column in REQUIRED_COLUMNS
        if df[column].isnull().any()
    ]

    if missing_required:
        errors.append(
            "Missing values found in required columns: "
            + ", ".join(missing_required)
        )

    # --------------------------------------------------------
    # 3. Duplicate rows
    # --------------------------------------------------------

    duplicate_count = int(df.duplicated().sum())

    if duplicate_count > 0:
        warnings.append(
            f"{duplicate_count} duplicate rows detected."
        )

    # --------------------------------------------------------
    # 4. Binary columns
    # --------------------------------------------------------

    binary_columns = [
        "is_canceled",
        "is_repeated_guest",
    ]

    binary_report = {}

    for column in binary_columns:
        invalid_values = sorted(
            df[column].dropna().unique().tolist()
        )

        invalid_values = [
            value
            for value in invalid_values
            if value not in [0, 1]
        ]

        binary_report[column] = {
            "valid_values": [0, 1],
            "invalid_values": [
                str(value) for value in invalid_values
            ],
        }

        if invalid_values:
            errors.append(
                f"Invalid values in {column}: {invalid_values}"
            )

    # --------------------------------------------------------
    # 5. Non-negative numerical columns
    # --------------------------------------------------------

    numerical_report = {}

    for column in NON_NEGATIVE_COLUMNS:
        invalid_count = int(
            (df[column].dropna() < 0).sum()
        )

        numerical_report[column] = {
            "negative_values": invalid_count,
        }

        if invalid_count > 0:
            errors.append(
                f"{invalid_count} negative values found "
                f"in {column}."
            )

    # ADR can contain unusual values. Report them without
    # automatically rejecting the dataset.
    negative_adr = int((df["adr"].dropna() < 0).sum())

    if negative_adr > 0:
        warnings.append(
            f"{negative_adr} negative ADR values detected. "
            "Review these observations."
        )

    numerical_report["adr"] = {
        "negative_values": negative_adr,
    }

    # --------------------------------------------------------
    # 6. Categorical values
    # --------------------------------------------------------

    categorical_rules = {
        "hotel": VALID_HOTELS,
        "arrival_date_month": VALID_MONTHS,
        "reservation_status": VALID_RESERVATION_STATUSES,
    }

    categorical_report = {}

    for column, valid_values in categorical_rules.items():
        observed_values = df[column].dropna().unique().tolist()

        invalid_values = [
            value
            for value in observed_values
            if value not in valid_values
        ]

        categorical_report[column] = {
            "invalid_values": [
                str(value) for value in invalid_values
            ],
        }

        if invalid_values:
            errors.append(
                f"Unexpected categories in {column}: "
                f"{invalid_values}"
            )

    # --------------------------------------------------------
    # 7. Date validation
    # --------------------------------------------------------

    invalid_dates = int(
        pd.to_datetime(
            df["reservation_status_date"],
            errors="coerce",
        ).isna().sum()
    )

    if invalid_dates > 0:
        errors.append(
            f"{invalid_dates} invalid reservation status dates."
        )

    # --------------------------------------------------------
    # 8. Final report
    # --------------------------------------------------------

    status = "PASSED" if not errors else "FAILED"

    report = {
        "status": status,
        "dataset": {
            "rows": int(rows),
            "columns": int(columns),
        },
        "missing_values": {
            "total": int(missing_values.sum()),
            "by_column": missing_report,
        },
        "duplicates": duplicate_count,
        "binary_checks": binary_report,
        "numerical_checks": numerical_report,
        "categorical_checks": categorical_report,
        "invalid_dates": invalid_dates,
        "errors": errors,
        "warnings": warnings,
    }

    logger.info("Validation status: %s", status)
    logger.info("Errors: %s", len(errors))
    logger.info("Warnings: %s", len(warnings))

    return report


# ============================================================
# SAVE REPORT
# ============================================================

def save_report(report: dict, output_path: Path) -> None:
    """Save validation results as a JSON report."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    logger.info("Validation report saved: %s", output_path)


# ============================================================
# CLI
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Hotel Booking Demand data validation"
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Path to the original CSV dataset",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Path to the JSON validation report",
    )

    args = parser.parse_args()

    try:
        # Ingestion includes checksum and schema verification.
        df = ingest_data(
            input_path=args.input,
            record_source=False,
        )

        report = validate_data(df)

        save_report(report, args.output)

        if report["status"] == "FAILED":
            raise SystemExit(1)

        logger.info("Data validation completed successfully.")

    except (FileNotFoundError, ValueError, KeyError) as error:
        logger.error("%s", error)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
