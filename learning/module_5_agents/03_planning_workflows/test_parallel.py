import asyncio

from agent_core.tools.policy import (
    ToolPermissionPolicy
)

from .fixtures import plan

from .tools.bootstrap import initialize_travel_tools

from .agents.react_agent import (
    create_travel_agent_config
)

from .planning.executor import PlanExecutor

from .planning.async_executor import (
    AsyncPlanExecutor
)

from .planning.simulated_executor import (
    SimulatedToolExecutor
)


registry = initialize_travel_tools()

config = create_travel_agent_config()

tool_executor = SimulatedToolExecutor(registry)

policy = ToolPermissionPolicy(
    allowed_tools=config.allowed_tools
)


sequential_executor = PlanExecutor(
    executor=tool_executor,
    policy=policy,
    optional_tools=frozenset({
        "get_weather"
    })
)


async_executor = AsyncPlanExecutor(
    executor=tool_executor,
    policy=policy,
    optional_tools=frozenset({
        "get_weather"
    }),
    max_concurrency=4
)


async def main():

    print("\nSEQUENTIAL EXECUTION")

    sequential_result = await asyncio.to_thread(
        sequential_executor.execute,
        plan
    )

    print("\nCONCURRENT EXECUTION")

    failure_plan = plan.model_copy(deep=True)

    # failure_plan.steps[2].arguments = {
    #     "city": "London"
    # }

    concurrent_result = (
        await async_executor.execute_async(failure_plan)
    )

    print(concurrent_result.model_dump_json(indent=2))

    sequential_time = sequential_result.duration_ms

    concurrent_time = concurrent_result.duration_ms

    improvement = (
        (sequential_time - concurrent_time)
        / sequential_time
    ) * 100

    print("\nPERFORMANCE COMPARISON")

    print("Sequential:", sequential_time, "ms")

    print("Concurrent:", concurrent_time, "ms")

    print("Improvement:", round(improvement, 2), "%")

    assert sequential_result.status == "completed"

    assert concurrent_result.status == "completed"

    assert (
        sequential_result.completed_tasks
        == concurrent_result.completed_tasks
        == 5
    )

    for result in [sequential_result, concurrent_result]:

        cost_task = next(
            task
            for task in result.tasks
            if task.tool_name == "calculate_trip_cost"
        )

        assert cost_task.result.data["total_cost"] == 17000


if __name__ == "__main__":

    asyncio.run(main())