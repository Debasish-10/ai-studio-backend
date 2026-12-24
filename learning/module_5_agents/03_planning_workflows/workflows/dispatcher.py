import json

from agent_core.tools.executor import ToolExecutor
from agent_core.tools.policy import ToolPermissionPolicy

from ..models import (
    TravelRequest,
    TravelIntent,
    RoutingResult
)

from .conditional import ConditionalTravelWorkflow

from ..models import LLMRoutingResult


class TravelDispatcher:

    def __init__(
        self,
        executor: ToolExecutor,
        policy: ToolPermissionPolicy,
        workflow: ConditionalTravelWorkflow
    ):

        self.executor = executor
        self.policy = policy
        self.workflow = workflow

    def _execute_tool(
        self,
        tool_name: str,
        arguments: dict
    ) -> dict:

        result = self.executor.execute(
            tool_name=tool_name,
            raw_arguments=json.dumps(arguments),
            policy=self.policy
        )

        return result.model_dump()

    def dispatch(
        self,
        routing_result: RoutingResult,
        request: TravelRequest
    ) -> dict:

        intent = routing_result.intent

        if intent == TravelIntent.FLIGHT_SEARCH:

            return self._execute_tool(
                "search_flights",
                {
                    "origin": request.origin,
                    "destination": request.destination
                }
            )

        if intent == TravelIntent.HOTEL_SEARCH:

            return self._execute_tool(
                "search_hotels",
                {
                    "destination": request.destination,
                    "nights": request.days - 1
                }
            )

        if intent == TravelIntent.WEATHER:

            return self._execute_tool(
                "get_weather",
                {
                    "city": request.destination
                }
            )

        if intent == TravelIntent.ATTRACTIONS:

            return self._execute_tool(
                "get_attractions",
                {
                    "destination": request.destination
                }
            )

        if intent == TravelIntent.TRIP_PLAN:

            result = self.workflow.run(request)

            return result.model_dump()

        return {
            "success": False,
            "error": "Unsupported travel request",
            "error_code": "UNKNOWN_INTENT"
        }


    def dispatch_extracted(
        self,
        routing_result: LLMRoutingResult
    ) -> dict:

        intent = routing_result.intent

        # 1. Unsupported intent

        if intent == TravelIntent.UNKNOWN:

            return {
                "success": False,
                "error_code": "UNKNOWN_INTENT",
                "message": "Unsupported travel request"
            }

        # 2. Check missing information

        missing = routing_result.get_missing_fields()

        if missing:

            return {
                "success": False,
                "error_code": "MISSING_INFORMATION",
                "missing_fields": missing,
                "message": (
                    "Please provide: "
                    + ", ".join(missing)
                )
            }

        # 3. Flight search

        if intent == TravelIntent.FLIGHT_SEARCH:

            return self._execute_tool(
                "search_flights",
                {
                    "origin": routing_result.origin,
                    "destination": routing_result.destination
                }
            )

        # 4. Hotel search

        if intent == TravelIntent.HOTEL_SEARCH:

            return self._execute_tool(
                "search_hotels",
                {
                    "destination": routing_result.destination,
                    "nights": routing_result.nights
                }
            )

        # 5. Weather lookup

        if intent == TravelIntent.WEATHER:

            return self._execute_tool(
                "get_weather",
                {
                    "city": routing_result.destination
                }
            )

        # 6. Attraction search

        if intent == TravelIntent.ATTRACTIONS:

            return self._execute_tool(
                "get_attractions",
                {
                    "destination": routing_result.destination
                }
            )

        # 7. Complete travel workflow

        if intent == TravelIntent.TRIP_PLAN:

            request = TravelRequest(
                origin=routing_result.origin,
                destination=routing_result.destination,
                days=routing_result.days,
                budget=routing_result.budget
            )

            return self.workflow.run(
                request
            ).model_dump()

        return {
            "success": False,
            "error_code": "UNKNOWN_INTENT"
        }