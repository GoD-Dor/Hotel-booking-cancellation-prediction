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

DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "processed" / "hotel_bookings_cleaned.csv"

DEFAULT_REPORT = PROJECT_ROOT / "reports" / "data_cleaning.json"


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)


# ============================================================
# DATA CLEANING
# ============================================================


def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean the Hotel Booking Demand dataset."""

    logger.info("Starting data cleaning...")

    original_rows = len(df)

    report = {
        "original_rows": int(original_rows),
        "original_columns": len(df.columns),
        "operations": {},
    }

    # --------------------------------------------------------
    # 1. Detect exact duplicate rows without removing them
    # --------------------------------------------------------

    duplicate_mask = df.duplicated(keep=False)

    duplicate_rows = int(duplicate_mask.sum())
    duplicate_extra_occurrences = int(df.duplicated().sum())

    duplicate_groups = int(df.loc[duplicate_mask].drop_duplicates().shape[0])

    # Preserve all observations and flag records belonging
    # to an exact duplicate group.
    df["possible_duplicate"] = duplicate_mask.astype(bool)

    report["operations"]["duplicate_analysis"] = {
        "duplicate_groups": duplicate_groups,
        "rows_in_duplicate_groups": duplicate_rows,
        "extra_occurrences": duplicate_extra_occurrences,
        "rows_removed": 0,
        "policy": "preserve_and_flag",
    }
    report["operations"]["duplicate_analysis"]["duplicate_rows_percentage"] = (
        round(
            duplicate_rows / original_rows * 100,
            2,
        )
        if original_rows
        else 0.0
    )

    logger.info(
        "Detected %s duplicate groups involving %s rows. Preserved all observations.",
        duplicate_groups,
        duplicate_rows,
    )

    # --------------------------------------------------------
    # 2. Handle missing children values
    # --------------------------------------------------------

    missing_children = int(df["children"].isna().sum())

    # Policy: assume missing children values represent zero.
    df["children"] = df["children"].fillna(0).astype("int64")

    report["operations"]["children_missing_filled_with_zero"] = missing_children

    logger.info(
        "Filled %s missing children values with 0.",
        missing_children,
    )

    # --------------------------------------------------------
    # 3. Handle negative ADR values
    # --------------------------------------------------------

    negative_adr = int((df["adr"] < 0).sum())

    # Negative ADR values are invalid for this analysis.
    # Preserve the observation but mark ADR as missing.
    df.loc[df["adr"] < 0, "adr"] = float("nan")

    report["operations"]["negative_adr_replaced_with_nan"] = negative_adr

    logger.info(
        "Replaced %s negative ADR values with NaN.",
        negative_adr,
    )

    # --------------------------------------------------------
    # 4. Preserve other missing values
    # --------------------------------------------------------

    preserved_missing = {
        column: int(df[column].isna().sum())
        for column in ["country", "agent", "company"]
    }

    report["operations"]["preserved_missing_values"] = preserved_missing

    # --------------------------------------------------------
    # 5. Final dataset information
    # --------------------------------------------------------

    report["cleaned_rows"] = len(df)
    report["cleaned_columns"] = len(df.columns)
    report["rows_removed"] = int(original_rows - len(df))
    report["remaining_missing_values"] = {
        column: int(count) for column, count in df.isna().sum().items() if count > 0
    }

    logger.info("Data cleaning completed.")
    logger.info("Original rows: %s", original_rows)
    logger.info("Cleaned rows: %s", len(df))
    logger.info("Remaining columns: %s", len(df.columns))

    return df, report


# ============================================================
# SAVE OUTPUTS
# ============================================================


def save_outputs(
    df: pd.DataFrame,
    report: dict,
    output_path: Path,
    report_path: Path,
) -> None:
    """Save the cleaned dataset and cleaning report."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(output_path, index=False)

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    logger.info("Cleaned dataset saved: %s", output_path)
    logger.info("Cleaning report saved: %s", report_path)


# ============================================================
# CLI
# ============================================================


def main():

    parser = argparse.ArgumentParser(description="Hotel Booking Demand data cleaning")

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
        help="Path to the cleaned CSV dataset",
    )

    parser.add_argument(
        "--report",
        type=Path,
        default=DEFAULT_REPORT,
        help="Path to the JSON cleaning report",
    )

    args = parser.parse_args()

    try:
        # Always load and verify the original source.
        df = ingest_data(
            input_path=args.input,
            record_source=False,
        )

        cleaned_df, report = clean_data(df)

        save_outputs(
            cleaned_df,
            report,
            args.output,
            args.report,
        )

        logger.info("Cleaning pipeline completed successfully.")

    except (FileNotFoundError, ValueError, KeyError) as error:
        logger.error("%s", error)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
