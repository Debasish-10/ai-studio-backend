import json

from .sequential import SequentialTravelWorkflow

from ..models import (
    TravelRequest,
    ConditionalTravelResult
)


class ConditionalTravelWorkflow(
    SequentialTravelWorkflow
):

    def run(
        self,
        request: TravelRequest
    ) -> ConditionalTravelResult:

        warnings = []
        fallback_used = False

        # Step 1: Search flights
        flight = self._execute(
            "search_flights",
            {
                "origin": request.origin,
                "destination": request.destination
            }
        )

        # Step 2: Search standard hotels
        hotel = self._execute(
            "search_hotels",
            {
                "destination": request.destination,
                "nights": request.days - 1
            }
        )

        # Step 3: Optional weather retrieval
        weather = self._get_optional_weather(
            request.destination,
            warnings
        )

        # Step 4: Search attractions
        attractions = self._execute(
            "get_attractions",
            {
                "destination": request.destination
            }
        )

        # Step 5: Calculate initial cost
        total_cost = self._calculate_cost(
            flight,
            hotel,
            attractions
        )

        print("Initial cost:", total_cost)

        # Step 6: Conditional branching
        if total_cost > request.budget:

            print("Budget exceeded.")
            print("Searching cheaper accommodation.")

            budget_hotel = self._execute(
                "search_budget_hotels",
                {
                    "destination": request.destination,
                    "nights": request.days - 1
                }
            )

            alternative_cost = self._calculate_cost(
                flight,
                budget_hotel,
                attractions
            )

            if alternative_cost < total_cost:

                hotel = budget_hotel
                total_cost = alternative_cost
                fallback_used = True

                warnings.append(
                    "Standard hotel exceeded budget. "
                    "Selected cheaper accommodation."
                )

        # Step 7: Final budget validation
        if total_cost > request.budget:

            warnings.append(
                "Available options exceed the budget."
            )

        return ConditionalTravelResult(
            origin=request.origin,
            destination=request.destination,
            days=request.days,
            flight=flight,
            hotel=hotel,
            weather=weather,
            attractions=attractions,
            total_cost=total_cost,
            budget=request.budget,
            remaining_budget=(
                request.budget - total_cost
            ),
            within_budget=(
                total_cost <= request.budget
            ),
            fallback_used=fallback_used,
            warnings=warnings
        )
    def _calculate_cost(
        self,
        flight: dict,
        hotel: dict,
        attractions: dict
    ) -> int:

        result = self._execute(
            "calculate_trip_cost",
            {
                "flight_cost": (
                    flight["round_trip_price"]
                ),
                "hotel_cost": (
                    hotel["total_price"]
                ),
                "sightseeing_cost": (
                    attractions["estimated_cost"]
                )
            }
        )

        return result["total_cost"]

    def _get_optional_weather(
        self,
        destination: str,
        warnings: list[str]
    ) -> dict | None:

        result = self.executor.execute(
            tool_name="get_weather",
            raw_arguments=json.dumps({
                "city": destination
            }),
            policy=self.policy
        )

        if result.success:
            return result.data

        if result.error_code == "TOOL_ERROR":

            warnings.append(
                "Weather information unavailable."
            )

            return None

        raise RuntimeError(
            f"Weather tool failed: {result.error_code}"
        )