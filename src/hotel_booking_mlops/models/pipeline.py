from hotel_booking_mlops.data.split import FEATURES
from hotel_booking_mlops.features.build_features import build_features


def add_features(X):
    """Recreate the added columns and keep only the model inputs."""
    # arrival_date_year is dropped: in training, 2017 meant "canceled"
    return build_features(X)[FEATURES].drop(columns=["arrival_date_year"])


def decide(probability, threshold):
    """1 means canceled. A probability equal to the threshold counts."""
    return int(probability >= threshold)
