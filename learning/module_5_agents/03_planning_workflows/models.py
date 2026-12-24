from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt
)
from enum import Enum

class TravelRequest(BaseModel):
    origin: str = Field(min_length=1)
    destination: str = Field(min_length=1)
    days: int = Field(ge=2)
    budget: int = Field(gt=0)


class TravelResult(BaseModel):
    origin: str
    destination: str
    days: int

    flight: dict
    hotel: dict
    weather: dict
    attractions: dict

    total_cost: int
    budget: int
    remaining_budget: int
    within_budget: bool

class ConditionalTravelResult(TravelResult):

    weather: dict | None = None

    fallback_used: bool = False

    warnings: list[str] = Field(
        default_factory=list
    )

class TravelIntent(str, Enum):

    FLIGHT_SEARCH = "flight_search"

    HOTEL_SEARCH = "hotel_search"

    WEATHER = "weather"

    ATTRACTIONS = "attractions"

    TRIP_PLAN = "trip_plan"

    UNKNOWN = "unknown"


class RoutingResult(BaseModel):

    intent: TravelIntent

    reason: str


class LLMRoutingResult(RoutingResult):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True
    )

    origin: str | None = Field(
        default=None,
        min_length=1
    )

    destination: str | None = Field(
        default=None,
        min_length=1
    )

    days: StrictInt | None = Field(
        default=None,
        ge=2
    )

    nights: StrictInt | None = Field(
        default=None,
        ge=1
    )

    budget: StrictInt | None = Field(
        default=None,
        gt=0
    )

    def get_missing_fields(self) -> list[str]:

        required_fields = {

            TravelIntent.FLIGHT_SEARCH: [
                "origin",
                "destination"
            ],

            TravelIntent.HOTEL_SEARCH: [
                "destination",
                "nights"
            ],

            TravelIntent.WEATHER: [
                "destination"
            ],

            TravelIntent.ATTRACTIONS: [
                "destination"
            ],

            TravelIntent.TRIP_PLAN: [
                "origin",
                "destination",
                "days",
                "budget"
            ]
        }

        required = required_fields.get(
            self.intent,
            []
        )

        return [
            field
            for field in required
            if getattr(self, field) is None
        ]