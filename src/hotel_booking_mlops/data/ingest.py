
import argparse
import hashlib
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_INPUT = PROJECT_ROOT / "data" / "raw" / "hotel_bookings.csv"

MANIFEST_PATH = (
    PROJECT_ROOT / "data" / "raw" / "source_manifest.json"
)

EXPECTED_COLUMNS = [
    "hotel",
    "is_canceled",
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
    "meal",
    "country",
    "market_segment",
    "distribution_channel",
    "is_repeated_guest",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "reserved_room_type",
    "assigned_room_type",
    "booking_changes",
    "deposit_type",
    "agent",
    "company",
    "days_in_waiting_list",
    "customer_type",
    "adr",
    "required_car_parking_spaces",
    "total_of_special_requests",
    "reservation_status",
    "reservation_status_date",
]

SOURCE_URL = (
    "https://www.kaggle.com/datasets/"
    "jessemostipak/hotel-booking-demand"
)


# ============================================================
# LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)


# ============================================================
# SHA-256
# ============================================================

def calculate_sha256(file_path: Path) -> str:
    """Calculate the SHA-256 checksum of a file."""

    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


# ============================================================
# SOURCE MANIFEST
# ============================================================

def save_manifest(
    file_path: Path,
    checksum: str,
    rows: int,
    columns: int,
) -> None:
    """Save dataset provenance information."""

    manifest = {
        "dataset_name": "Hotel Booking Demand",
        "source_url": SOURCE_URL,
        "original_authors": [
            "Nuno Antonio",
            "Ana Almeida",
            "Luis Nunes",
        ],
        "kaggle_uploader": "Jesse Mostipak",
        "license": "CC BY 4.0",
        "filename": file_path.name,
        "sha256": checksum,
        "rows": rows,
        "columns": columns,
        "ingested_at": datetime.now(UTC).isoformat(),
    }

    MANIFEST_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with MANIFEST_PATH.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4)

    logger.info("Source manifest saved: %s", MANIFEST_PATH)


def verify_manifest(checksum: str) -> None:
    """Verify that the source file matches the recorded checksum."""

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            "Source manifest not found. "
            "Run ingestion with --record-source first."
        )

    with MANIFEST_PATH.open(encoding="utf-8") as file:
        manifest = json.load(file)

    expected_checksum = manifest["sha256"]

    if checksum != expected_checksum:
        raise ValueError(
            "Dataset integrity check failed!\n"
            f"Expected: {expected_checksum}\n"
            f"Actual:   {checksum}\n"
            "Use --record-source only after deliberately "
            "reviewing a new dataset version."
        )

    logger.info("Dataset checksum verified successfully.")


# ============================================================
# INGESTION
# ============================================================

def ingest_data(
    input_path: Path,
    record_source: bool = False,
) -> pd.DataFrame:

    if not input_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {input_path}"
        )

    logger.info("Calculating SHA-256 checksum...")

    checksum = calculate_sha256(input_path)

    logger.info("SHA-256: %s", checksum)

    if record_source:
        logger.warning(
            "Recording this file as the approved source version."
        )
    else:
        verify_manifest(checksum)

    logger.info("Reading CSV dataset...")

    df = pd.read_csv(input_path)

    missing_columns = set(EXPECTED_COLUMNS) - set(df.columns)
    unexpected_columns = set(df.columns) - set(EXPECTED_COLUMNS)

    if missing_columns or unexpected_columns:
        raise ValueError(
            "Unexpected dataset schema.\n"
            f"Missing columns: {sorted(missing_columns)}\n"
            f"Unexpected columns: {sorted(unexpected_columns)}"
        )

    logger.info("Dataset loaded successfully.")
    logger.info("Rows: %s", len(df))
    logger.info("Columns: %s", len(df.columns))

    if record_source:
        save_manifest(
            input_path,
            checksum,
            len(df),
            len(df.columns),
        )

    return df


# ============================================================
# CLI
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Hotel Booking Demand dataset ingestion"
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Path to the original CSV dataset",
    )

    parser.add_argument(
        "--record-source",
        action="store_true",
        help="Record a new approved source checksum",
    )

    args = parser.parse_args()

    try:
        ingest_data(
          input_path=args.input,
          record_source=args.record_source,
              )

        logger.info("Ingestion completed successfully.")

    except (FileNotFoundError, ValueError, KeyError) as error:
        logger.error("%s", error)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
