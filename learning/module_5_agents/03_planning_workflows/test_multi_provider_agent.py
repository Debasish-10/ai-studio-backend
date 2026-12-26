import asyncio

from dataclasses import asdict

from dotenv import load_dotenv

from agent_core.providers.factory import (
    create_provider,
)

from agent_core.providers.agent_providers import (
    AgentProviders,
)

from agent_core.providers.tracked_provider import (
    TrackedProvider,
)

from .agents.dynamic_planning_agent import (
    DynamicPlanningAgent,
)

from .agents.react_agent import (
    create_travel_agent_config,
)

from .tools.bootstrap import (
    initialize_travel_tools,
)

from .planning.models import ReplanConfig

from .evaluation.models import (
    EvaluationMode,
    EvaluationPolicy,
    OptimizationConfig,
    ResponsePipelineConfig,
)


load_dotenv()

async def main():

    groq = TrackedProvider(
        provider=create_provider("groq"),
        name="groq",
    )

    gemini = TrackedProvider(
        provider=create_provider("gemini"),
        name="gemini",
    )

    providers = AgentProviders(
    planner=groq,
    replanner=groq,
    generator=gemini,
    evaluator=gemini,
    optimizer=groq,
)

    registry = initialize_travel_tools()

    agent_config = create_travel_agent_config()

    response_config = ResponsePipelineConfig(
        mode=EvaluationMode.HYBRID_OPTIMIZE,

        evaluation_policy=EvaluationPolicy(),

        optimization_config=OptimizationConfig(
            max_optimizations=2,
        ),
    )

    agent = DynamicPlanningAgent(
        provider=providers,

        registry=registry,

        config=agent_config,

        replan_config=ReplanConfig(
            max_replans=2,
        ),

        response_config=response_config,

        max_generation_retries=1,

        max_concurrency=4,

        pricing=None,
    )

    result = await agent.run(
        user_query=(
            "Plan a three-day trip from Kolkata "
            "to Bengaluru within 15000 INR. "
            "Include flights, affordable accommodation, "
            "weather, sightseeing, expense breakdown "
            "and a day-wise itinerary."
        ),

        user_id="user_101",

        thread_id="thread_501",

        expected_days=3,
    )


    print("\n========== FINAL RESPONSE ==========")

    print(result.content)

    print("\n========== AGENT METRICS ==========")

    print("Run ID:", result.run_id)

    print("Status:", result.status.value)

    print("Replans:", result.replan_count)

    print("LLM calls:", result.llm_calls)

    print("Tool calls:", result.tool_calls)

    print("Cache hits:", result.cache_hits)

    print("Total tokens:", result.total_tokens)

    print("Fallback:", result.used_fallback)

    print("Error:", result.error)

    print("\n========== GROQ METRICS ==========")

    print(asdict(groq.usage))

    print("\n========== GEMINI METRICS ==========")

    print(asdict(gemini.usage))


    provider_tokens = (
        groq.usage.total_tokens
        + gemini.usage.total_tokens
    )

    print("\n========== ACCOUNTING CHECK ==========")

    print(
        "Combined provider tokens:",
        provider_tokens,
    )

    print(
        "Agent context tokens:",
        result.total_tokens,
    )

    if (
        groq.usage.usage_complete
        and gemini.usage.usage_complete
        and result.usage_complete
    ):

        assert provider_tokens == result.total_tokens

        print("Token accounting verified.")

    else:

        print("Token accounting incomplete.")


if __name__ == "__main__":
    asyncio.run(main())