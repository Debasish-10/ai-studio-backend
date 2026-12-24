from agent_core.tools.bootstrap import initialize_tools
from agent_core.tools.registry import (
    ToolRegistry,
    ToolDefinition
)

from .functions import (
    search_flights,
    search_hotels,
    get_attractions,
    calculate_trip_cost,
    search_budget_hotels
)

from .schemas import (
    FlightArgs,
    HotelArgs,
    AttractionArgs,
    TripCostArgs
)


def initialize_travel_tools() -> ToolRegistry:

    # Reuse existing registered tools
    registry = initialize_tools()

    registry.register(
        ToolDefinition(
            name="search_flights",
            description="Search round-trip flights",
            function=search_flights,
            args_model=FlightArgs
        )
    )

    registry.register(
        ToolDefinition(
            name="search_hotels",
            description="Search hotels for a destination",
            function=search_hotels,
            args_model=HotelArgs
        )
    )

    registry.register(
        ToolDefinition(
            name="get_attractions",
            description="Find tourist attractions",
            function=get_attractions,
            args_model=AttractionArgs
        )
    )

    registry.register(
        ToolDefinition(
            name="calculate_trip_cost",
            description="Calculate total trip expenses",
            function=calculate_trip_cost,
            args_model=TripCostArgs
        )
    )

    registry.register(
        ToolDefinition(
            name="search_budget_hotels",
            description="Search lower-cost accommodation",
            function=search_budget_hotels,
            args_model=HotelArgs
        )
    )

    return registry