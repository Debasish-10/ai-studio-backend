import re

from ..models import TravelIntent, RoutingResult


class RuleBasedRouter:

    RULES = {
        TravelIntent.TRIP_PLAN: (
            r"\b(plan|planning|itinerary|trip|vacation)\b"
        ),

        TravelIntent.FLIGHT_SEARCH: (
            r"\b(flight|flights|airfare|airline)\b"
        ),

        TravelIntent.HOTEL_SEARCH: (
            r"\b(hotel|hotels|accommodation|stay)\b"
        ),

        TravelIntent.WEATHER: (
            r"\b(weather|temperature|rain|forecast)\b"
        ),

        TravelIntent.ATTRACTIONS: (
            r"\b(attractions?|sightseeing|tourist|"
            r"places to visit)\b"
        )
    }

    def route(self, query: str) -> RoutingResult:

        normalized_query = query.lower().strip()

        for intent, pattern in self.RULES.items():

            if re.search(pattern, normalized_query):

                return RoutingResult(
                    intent=intent,
                    reason=(
                        f"Matched keywords for "
                        f"{intent.value}"
                    )
                )

        return RoutingResult(
            intent=TravelIntent.UNKNOWN,
            reason="No supported intent matched"
        )