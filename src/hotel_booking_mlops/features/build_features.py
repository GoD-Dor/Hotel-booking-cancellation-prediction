
import argparse
import logging
from pathlib import Path

import pandas as pd

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_INPUT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "hotel_bookings_cleaned.csv"
)

DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "hotel_bookings_features.csv"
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
# FEATURE ENGINEERING
# ============================================================

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create additional features from hotel booking data."""

    logger.info("Starting feature engineering...")

    df = df.copy()

    # --------------------------------------------------------
    # 1. Total number of guests
    # --------------------------------------------------------

    df["total_guests"] = (
        df["adults"]
        + df["children"]
        + df["babies"]
    )

    # --------------------------------------------------------
    # 2. Total length of stay
    # --------------------------------------------------------

    df["total_nights"] = (
        df["stays_in_weekend_nights"]
        + df["stays_in_week_nights"]
    )

    # --------------------------------------------------------
    # 3. Arrival date
    # --------------------------------------------------------

    month_mapping = {
        month: index
        for index, month in enumerate(
            [
                "January", "February", "March",
                "April", "May", "June",
                "July", "August", "September",
                "October", "November", "December",
            ],
            start=1,
        )
    }

    month_number = df["arrival_date_month"].map(
        month_mapping
    )

    df["arrival_date"] = pd.to_datetime(
        {
            "year": df["arrival_date_year"],
            "month": month_number,
            "day": df["arrival_date_day_of_month"],
        },
        errors="coerce",
    )

    # --------------------------------------------------------
    # 4. Weekend stay indicator
    # --------------------------------------------------------

    df["has_weekend_stay"] = (
        df["stays_in_weekend_nights"] > 0
    ).astype(int)

    # --------------------------------------------------------
    # 5. Weekday stay indicator
    # --------------------------------------------------------

    df["has_weekday_stay"] = (
        df["stays_in_week_nights"] > 0
    ).astype(int)

    # --------------------------------------------------------
    # 6. Booking lead time categories
    # --------------------------------------------------------

    df["lead_time_category"] = pd.cut(
        df["lead_time"],
        bins=[-1, 7, 30, 90, 180, float("inf")],
        labels=[
            "Last Minute",
            "Short",
            "Medium",
            "Long",
            "Very Long",
        ],
    )

    # --------------------------------------------------------
    # 7. Total special requests indicator
    # --------------------------------------------------------

    df["has_special_requests"] = (
        df["total_of_special_requests"] > 0
    ).astype(int)

    # --------------------------------------------------------
    # 8. Family indicator
    # --------------------------------------------------------

    df["is_family"] = (
        (df["children"] + df["babies"]) > 0
    ).astype(int)

    logger.info(
        "Feature engineering completed. "
        "Original columns: %s | New columns: %s",
        len(df.columns) - 8,
        len(df.columns),
    )

    return df


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Hotel booking feature engineering"
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
    )

    args = parser.parse_args()

    try:
        if not args.input.exists():
            raise FileNotFoundError(
                f"Input file not found: {args.input}"
            )

        df = pd.read_csv(args.input)

        features_df = build_features(df)

        args.output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        features_df.to_csv(
            args.output,
            index=False,
        )

        logger.info(
            "Feature dataset saved: %s",
            args.output,
        )

        logger.info(
            "Final dataset shape: %s",
            features_df.shape,
        )

    except (FileNotFoundError, ValueError, KeyError) as error:
        logger.error("%s", error)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
