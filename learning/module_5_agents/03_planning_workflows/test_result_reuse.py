import asyncio

from agent_core.tools.executor import ToolExecutor
from agent_core.tools.policy import ToolPermissionPolicy

from .agents.react_agent import create_travel_agent_config
from .tools.bootstrap import initialize_travel_tools

from .planning.async_executor import AsyncPlanExecutor
from .planning.result_cache import ExecutionResultCache
from .planning.cached_executor import CachedToolExecutor
from .planning.validator import TravelPlanValidator

from .fixtures import plan


async def main():

    registry = initialize_travel_tools()

    agent_config = create_travel_agent_config()

    permission_policy = ToolPermissionPolicy(
        allowed_tools=agent_config.allowed_tools
    )

    tool_executor = ToolExecutor(registry)

    cache = ExecutionResultCache(
        cacheable_tools=frozenset({
            "search_flights",
            "search_hotels",
            "search_budget_hotels",
            "get_weather",
            "get_attractions",
            "calculate_trip_cost",
        })
    )

    cached_executor = CachedToolExecutor(
        executor=tool_executor,
        cache=cache,
    )

    plan_executor = AsyncPlanExecutor(
        executor=cached_executor,
        policy=permission_policy,
        optional_tools=frozenset({"get_weather"}),
        max_concurrency=4,
    )

    validator = TravelPlanValidator()

    # Initial plan
    initial_plan = plan.model_copy(deep=True)

    initial_plan.constraints.budget = 15000


    for step in initial_plan.steps:

        if step.tool_name == "search_budget_hotels":
            step.tool_name = "search_hotels"

    print("\n========== INITIAL EXECUTION ==========")

    initial_execution = await plan_executor.execute_async(
        plan=initial_plan,
    )

    initial_validation = validator.validate(
        initial_plan,
        initial_execution,
    )

    print("\nInitial cost:", initial_validation.total_cost)

    print("Cache statistics:", cache.stats())

    print(
        "Actual tool calls:",
        cached_executor.actual_tool_calls,
    )

    # Revised plan
    revised_plan = initial_plan.model_copy(deep=True)

    for step in revised_plan.steps:

        if step.tool_name == "search_flights":

            step.arguments = {
                "destination": "Bengaluru",
                "origin": "Kolkata",
            }

    for step in revised_plan.steps:

        if step.tool_name == "search_hotels":

            step.tool_name = "search_budget_hotels"

            step.description = "Find cheaper accommodation"

    print("\n========== REVISED EXECUTION ==========")

    revised_execution = await plan_executor.execute_async(
        plan=revised_plan,
    )

    revised_validation = validator.validate(
        revised_plan,
        revised_execution,
    )

    print("\nRevised cost:", revised_validation.total_cost)

    print("Cache statistics:", cache.stats())

    print(
        "Actual tool calls:",
        cached_executor.actual_tool_calls,
    )

    print("\n========== THIRD EXECUTION ==========")

    third_execution = await plan_executor.execute_async(
        plan=revised_plan,
    )

    print("Cache statistics:", cache.stats())

    print(
        "Actual tool calls:",
        cached_executor.actual_tool_calls,
    )


if __name__ == "__main__":
    asyncio.run(main())