from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt

VALID_MONTHS = Literal[
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]


class BookingRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hotel: Literal["City Hotel", "Resort Hotel"]
    lead_time: StrictInt = Field(ge=0)
    arrival_date_year: StrictInt = Field(ge=2000, le=2100)
    arrival_date_month: VALID_MONTHS
    arrival_date_week_number: StrictInt = Field(ge=1, le=53)
    arrival_date_day_of_month: StrictInt = Field(ge=1, le=31)
    stays_in_weekend_nights: StrictInt = Field(ge=0)
    stays_in_week_nights: StrictInt = Field(ge=0)
    adults: StrictInt = Field(ge=0)
    children: StrictFloat | StrictInt | None = Field(default=0.0, ge=0)
    babies: StrictInt = Field(ge=0)
    country: str | None = "PRT"
    is_repeated_guest: Literal[0, 1]
    previous_cancellations: StrictInt = Field(ge=0)
    previous_bookings_not_canceled: StrictInt = Field(ge=0)
    meal: str
    market_segment: str
    distribution_channel: str
    reserved_room_type: str
    deposit_type: str
    customer_type: str
    required_car_parking_spaces: StrictInt = Field(ge=0)


class PredictionResponse(BaseModel):
    cancellation_probability: float
    predicted_class: int
    threshold: float
    model_version: str
