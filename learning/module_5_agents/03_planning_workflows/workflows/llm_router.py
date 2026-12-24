import json

from agent_core.providers.base import LLMProvider

from ..models import LLMRoutingResult


class LLMRouter:

    def __init__(self, provider: LLMProvider):

        self.provider = provider

    def route(self, query: str) -> LLMRoutingResult:

        system_prompt = """
        You are a travel intent classification
        and entity extraction system.

        Your responsibility is to classify the
        user's request and extract travel parameters.

        Supported intents:

        flight_search:
        User wants to search for flights.

        hotel_search:
        User wants accommodation or a place to stay.

        weather:
        User wants weather information.

        attractions:
        User wants sightseeing or tourist places.

        trip_plan:
        User wants a complete travel itinerary.

        unknown:
        Unsupported requests, general explanations,
        or ambiguous requests that cannot be
        represented by one supported intent.

        Rules:

        1. Extract only information provided or
           clearly implied by the user.

        2. Never invent missing information.

        3. Use null for unavailable entities.

        4. Convert written numbers into integers.

        5. Budget must be expressed in whole INR
           when provided in INR.

        6. For weather queries, store the requested
           city in destination.

        7. Return a brief reason for classification.

        8. Do not execute any tools.

        9. Return only a valid JSON object.
           Do not include markdown or explanations.
        """

        schema = LLMRoutingResult.model_json_schema()

        system_prompt += (
            "\nFollow this JSON schema:\n"
            + json.dumps(schema)
        )

        messages = [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": query
            }
        ]

        response = self.provider.invoke(
            messages=messages,
            tools=[],
            max_completion_tokens=1024
        )

        if response.finish_reason != "stop":

            raise RuntimeError(
                f"Unexpected finish reason: "
                f"{response.finish_reason}"
            )

        if not response.content:

            raise RuntimeError(
                "Empty routing response"
            )

        return LLMRoutingResult.model_validate_json(
            response.content
        )