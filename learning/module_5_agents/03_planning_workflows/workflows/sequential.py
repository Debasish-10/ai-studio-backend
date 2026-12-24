import json

from agent_core.tools.executor import ToolExecutor
from agent_core.tools.policy import ToolPermissionPolicy

from ..models import TravelRequest, TravelResult


class SequentialTravelWorkflow:

    def __init__(
        self,
        executor: ToolExecutor,
        policy: ToolPermissionPolicy
    ):
        self.executor = executor
        self.policy = policy

    def _execute(
        self,
        tool_name: str,
        arguments: dict
    ) -> dict:

        print(f"Executing: {tool_name}")

        result = self.executor.execute(
            tool_name=tool_name,
            raw_arguments=json.dumps(arguments),
            policy=self.policy
        )

        if not result.success:
            raise RuntimeError(
                f"{tool_name} failed: "
                f"{result.error_code} - {result.error}"
            )

        return result.data

    def run(
        self,
        request: TravelRequest
    ) -> TravelResult:

        # Step 1: Search flights
        flight = self._execute(
            "search_flights",
            {
                "origin": request.origin,
                "destination": request.destination
            }
        )

        # Step 2: Search hotels
        hotel = self._execute(
            "search_hotels",
            {
                "destination": request.destination,
                "nights": request.days - 1
            }
        )

        # Step 3: Get weather
        weather = self._execute(
            "get_weather",
            {
                "city": request.destination
            }
        )

        # Step 4: Find attractions
        attractions = self._execute(
            "get_attractions",
            {
                "destination": request.destination
            }
        )

        # Step 5: Calculate total cost
        cost = self._execute(
            "calculate_trip_cost",
            {
                "flight_cost": flight["round_trip_price"],
                "hotel_cost": hotel["total_price"],
                "sightseeing_cost": (
                    attractions["estimated_cost"]
                )
            }
        )

        total_cost = cost["total_cost"]

        # Step 6: Construct final result
        return TravelResult(
            origin=request.origin,
            destination=request.destination,
            days=request.days,
            flight=flight,
            hotel=hotel,
            weather=weather,
            attractions=attractions,
            total_cost=total_cost,
            budget=request.budget,
            remaining_budget=request.budget - total_cost,
            within_budget=total_cost <= request.budget
        )