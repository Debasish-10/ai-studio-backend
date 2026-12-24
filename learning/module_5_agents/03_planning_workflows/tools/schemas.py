from pydantic import Field

from agent_core.tools.schemas import ToolArgs


class FlightArgs(ToolArgs):
    origin: str = Field(min_length=1)
    destination: str = Field(min_length=1)


class HotelArgs(ToolArgs):
    destination: str = Field(min_length=1)
    nights: int = Field(ge=1)


class AttractionArgs(ToolArgs):
    destination: str = Field(min_length=1)


class TripCostArgs(ToolArgs):
    flight_cost: int = Field(ge=0)
    hotel_cost: int = Field(ge=0)
    sightseeing_cost: int = Field(ge=0)