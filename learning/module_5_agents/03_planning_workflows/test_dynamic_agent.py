import asyncio
import os

from dotenv import load_dotenv
from groq import Groq

from agent_core.providers.groq_provider import GroqProvider

from .tools.bootstrap import initialize_travel_tools

from .agents.react_agent import (
    create_travel_agent_config,
)

from .agents.dynamic_planning_agent import (
    DynamicPlanningAgent,
)

from .planning.models import ReplanConfig

from .fixtures import plan

from unittest.mock import patch

from .planning.replanner import TravelReplanner

from .planning.exceptions import (
    InvalidPlanError,
    TruncatedPlanError,
)

from .planning.response_generator import (
    TravelResponseGenerator,
    ResponseGenerationError,
)


load_dotenv()


async def main():

    provider = GroqProvider(
        client=Groq(),
        model=os.environ["GROQ_MODEL"],
    )

    registry = initialize_travel_tools()

    agent_config = create_travel_agent_config()


    replan_config = ReplanConfig(
        max_replans=2,
    )

    agent = DynamicPlanningAgent(
        provider=provider,
        registry=registry,
        config=agent_config,
        replan_config=replan_config,
        max_concurrency=4,
        max_generation_retries=1,
    )

    budget = 20000

    user_query = (
        "Plan a three-day trip from Kolkata "
        f"to Bengaluru within {budget} INR."
    )

    initial_plan = plan.model_copy(deep=True)

    initial_plan.constraints.budget = budget

    for step in initial_plan.steps:

        if step.tool_name == "search_budget_hotels":
            step.tool_name = "search_hotels"

    # result = await agent.run(
    #     user_query=user_query,
    #     user_id="user_101",
    #     thread_id="thread_501",
    #     # initial_plan=initial_plan,
    # )

    revised_plan = initial_plan.model_copy(deep=True)

    for step in revised_plan.steps:

        if step.tool_name == "search_hotels":

            step.tool_name = "search_budget_hotels"


    with patch.object(
    TravelResponseGenerator,
    "generate",
    side_effect=ResponseGenerationError(
        "Simulated summarization failure."
    ),
) as mock_generate:

        result = await agent.run(
                user_query=user_query,
                initial_plan=initial_plan,
            )

        mock_generate.assert_called_once()

    print("\n========== FINAL RESULT ==========")

    print("Run ID:", result.run_id)

    print("Status:", result.status.value)

    print("Reason:", result.reason)

    if result.validation:

        print(
            "Final trip cost:",
            result.validation.total_cost,
        )

        print(
            "Remaining budget:",
            result.validation.remaining_budget,
        )

    print("\n========== EXECUTION METRICS ==========")

    print("Unique plans:", result.unique_plans)

    print("Replanning attempts:", result.replan_count)

    print("LLM calls:", result.llm_calls)

    print("Tool calls:", result.tool_calls)

    print(
        "Logical tool requests:",
        result.logical_tool_requests,
    )

    print("Cache hits:", result.cache_hits)

    print("Prompt tokens:", result.prompt_tokens)

    print("Completion tokens:", result.completion_tokens)

    print("Total tokens:", result.total_tokens)

    print("Estimated cost:", result.estimated_cost_usd)

    print("Cost tracking complete:", result.cost_complete)

    print("Duration:", result.duration_ms, "ms")

    print("\n========== USER RESPONSE ==========")

    print(result.content)


    print("\n========== RECOVERY METRICS ==========")

    print(
        "Generation retries:",
        result.generation_retries,
    )

    print(
        "Generation failures:",
        result.generation_failures,
    )

    print(
        "Fallback used:",
        result.used_fallback,
    )

    print(
        "Error:",
        result.error,
    )


    print("\n========== EXECUTION HISTORY ==========")

    for iteration in result.iterations:

        print(f"\nIteration {iteration.iteration}")

        print(
            "Fingerprint:",
            iteration.plan_fingerprint[:12],
        )

        print(
            "Cost:",
            iteration.validation.total_cost,
        )

        print(
            "Decision:",
            iteration.decision.action.value,
        )

        print(
            "Reason:",
            iteration.decision.reason,
        )

        print(
            "Cumulative tool calls:",
            iteration.cumulative_tool_calls,
        )

        print(
            "Cumulative cache hits:",
            iteration.cumulative_cache_hits,
        )

        print(
            "Cumulative tokens:",
            iteration.cumulative_tokens,
        )

        print(
            "Execution duration:",
            round(iteration.duration_ms, 2),
            "ms",
        )


if __name__ == "__main__":
    asyncio.run(main())