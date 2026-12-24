
TOOL_OUTPUT_FIELDS = {

    "search_flights": [
        "airline",
        "origin",
        "destination",
        "round_trip_price"
    ],

    "search_hotels": [
        "hotel",
        "destination",
        "price_per_night",
        "nights",
        "total_price"
    ],

    "search_budget_hotels": [
        "hotel",
        "destination",
        "price_per_night",
        "nights",
        "total_price"
    ],

    "get_weather": [
        "city",
        "temperature",
        "condition"
    ],

    "get_attractions": [
        "destination",
        "places",
        "estimated_cost"
    ],

    "calculate_trip_cost": [
        "total_cost"
    ]
}


import json
import re

from agent_core.providers.base import LLMProvider
from agent_core.tools.registry import ToolRegistry

from .models import ExecutionPlan

from .dependencies import DependencyResolver

from pydantic import ValidationError

from .exceptions import (
    TruncatedPlanError,
    InvalidPlanError,
)

class TravelPlanner:

    def __init__(
        self,
        provider: LLMProvider,
        registry: ToolRegistry,
        allowed_tools: frozenset[str]
    ):

        self.provider = provider
        self.registry = registry
        self.allowed_tools = allowed_tools

    def _get_tool_catalog(self) -> list[dict]:

        schemas = self.registry.get_schemas(
            allowed_tools=self.allowed_tools
        )

        return [
            {
                "name": schema["function"]["name"],

                "description": (
                    schema["function"]["description"]
                ),

                "parameters": (
                    schema["function"]["parameters"]
                ),

                "output_fields": TOOL_OUTPUT_FIELDS[
                    schema["function"]["name"]
                ]
            }
            for schema in schemas
        ]

    def _build_system_prompt(self) -> str:

        tool_catalog = self._get_tool_catalog()

        plan_schema = (
            ExecutionPlan.model_json_schema()
        )

        return f"""
        You are a travel execution planner.

        Your responsibility is to generate a structured
        execution plan for the user's request.

        You must only generate a plan.
        Do not execute any tools.

        Available tools:

        {json.dumps(tool_catalog, indent=2)}

        Planning rules:

        1. Use only the available tools.

        2. Break the user's goal into individual tasks.

        3. Every task must use exactly one tool.

        4. Assign a unique positive integer ID to each task.
           IDs need not be consecutive.

        5. Declare all task dependencies explicitly.

        6. Task IDs do not determine execution order.

        7. Tasks may appear in any order in the JSON array.

        8. Never create circular dependencies.

        9. Declare a dependency whenever a task requires
           another task's output.
        
        10. Do not introduce unnecessary dependencies
            between independent operations.

        11. In depends_on, list each prerequisite task ID
            exactly once. Use [] for independent tasks.

        12. Include all required tool arguments.

        13. To use a prerequisite's output, set the argument
            to "$step_<id>.<field>". Use the task's ID even
            if it appears later in the array. For example,
            "$step_7.round_trip_price" requires 7 in depends_on.

        14. Use only output fields listed for the referenced
            tool in the tool catalog.

        15. Never invent tool results or prices.

        16. For a three-day trip, assume two nights
            unless explicitly specified otherwise.

        17. For complete trip plans, include exactly one
            calculate_trip_cost task that depends on the
            tasks supplying its cost inputs.

        18. Avoid unnecessary and duplicate operations.

        19. Set constraints.budget to the user's exact budget
            in whole INR, or null if no budget is provided.
            Never invent or change the requested budget.

        20. Return only a valid JSON object matching the schema.

        Required response schema:

        {json.dumps(plan_schema, indent=2)}
        """

    def create_plan(
        self,
        user_query: str
    ) -> ExecutionPlan:

        messages = [
            {
                "role": "system",
                "content": self._build_system_prompt()
            },
            {
                "role": "user",
                "content": user_query
            }
        ]

        response = self.provider.invoke(
            messages=messages,
            tools=[],
            max_completion_tokens=2048
        )

        if response.finish_reason == "length":

            raise TruncatedPlanError(
                "Initial plan generation reached the token limit."
            )

        if response.finish_reason != "stop":

            raise InvalidPlanError(
                f"Unexpected finish reason: "
                f"{response.finish_reason}"
            )

        if not response.content:

            raise InvalidPlanError(
                "Planner returned empty content."
            )

        try:

            cleaned_content = self._clean_json_response(
                response.content
            )

            plan = ExecutionPlan.model_validate_json(
                cleaned_content
            )

            self._validate_plan(plan)

        except (ValidationError, ValueError) as exc:

            raise InvalidPlanError(
                f"Invalid execution plan: {exc}"
            ) from exc

        return plan


    def _validate_plan(
        self,
        plan: ExecutionPlan
    ) -> None:

        resolver = DependencyResolver()

        # Validate the complete graph first

        resolver.resolve_levels(plan)

        steps_by_id = {
            step.id: step
            for step in plan.steps
        }

        # Validate tools and permissions

        for step in plan.steps:

            if step.tool_name not in self.allowed_tools:

                raise ValueError(
                    f"Unauthorized tool: {step.tool_name}"
                )

            tool = self.registry.get(step.tool_name)

            if tool is None:

                raise ValueError(
                    f"Unknown tool: {step.tool_name}"
                )

            if step.tool_name not in TOOL_OUTPUT_FIELDS:

                raise ValueError(
                    f"Missing output metadata: {step.tool_name}"
                )

        # Validate output references

        for step in plan.steps:

            for value in step.arguments.values():

                if not isinstance(value, str):
                    continue

                if not value.startswith("$step_"):
                    continue

                match = re.fullmatch(
                    r"\$step_(\d+)\.(\w+)",
                    value
                )

                if not match:

                    raise ValueError(
                        f"Invalid reference: {value}"
                    )

                dependency_id = int(match.group(1))

                field_name = match.group(2)

                if dependency_id not in step.depends_on:

                    raise ValueError(
                        f"Undeclared dependency: {value}"
                    )

                dependency_step = (
                    steps_by_id[dependency_id]
                )

                output_fields = TOOL_OUTPUT_FIELDS[
                    dependency_step.tool_name
                ]

                if field_name not in output_fields:

                    raise ValueError(
                        f"Invalid output field: {value}"
                    )
                
    @staticmethod
    def _clean_json_response(content: str) -> str:

        content = content.strip()

        if content.startswith("```"):

            content = re.sub(
                r"^```(?:json)?\s*",
                "",
                content,
                flags=re.IGNORECASE
            )

            content = re.sub(
                r"\s*```$",
                "",
                content
            )

        return content.strip()