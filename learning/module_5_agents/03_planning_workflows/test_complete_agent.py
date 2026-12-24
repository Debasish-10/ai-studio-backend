import asyncio
import os

from dotenv import load_dotenv

from groq import Groq

from agent_core.providers.groq_provider import (
    GroqProvider,
)

from .agents.react_agent import (
    create_travel_agent_config,
)

from .agents.dynamic_planning_agent import (
    DynamicPlanningAgent,
)

from .tools.bootstrap import initialize_travel_tools

from .planning.models import ReplanConfig

from .evaluation.models import (
    EvaluationMode,
    EvaluationPolicy,
    OptimizationConfig,
    ResponsePipelineConfig,
)

from .fixtures import plan


load_dotenv()

async def main():

    provider = GroqProvider(
        client=Groq(),
        model=os.environ["GROQ_MODEL"],
    )

    registry = initialize_travel_tools()

    agent_config = create_travel_agent_config()

    response_config = ResponsePipelineConfig(
        mode=EvaluationMode.HYBRID_OPTIMIZE,

        evaluation_policy=EvaluationPolicy(
            minimum_overall_score=80,
            minimum_groundedness=4,
            minimum_relevance=4,
            minimum_instruction_following=4,
        ),

        optimization_config=OptimizationConfig(
            max_optimizations=2,
            max_consecutive_no_improvement=2,
            minimum_score_improvement=4,
            max_completion_tokens=2048,
        ),

        draft_completion_tokens=2048,
    )

    agent = DynamicPlanningAgent(
        provider=provider,
        registry=registry,
        config=agent_config,
        replan_config=ReplanConfig(
            max_replans=2
        ),
        response_config=response_config,
        max_generation_retries=1,
        max_concurrency=4,
    )

    budget = 15000
    

    user_query = (
        "Plan a three-day trip from Kolkata "
        f"to Bengaluru within {budget} INR. "
        "Include flights, accommodation, weather, "
        "sightseeing, an expense breakdown and "
        "a day-wise itinerary."
    )

    # initial_plan = plan.model_copy(deep=True)

    # initial_plan.constraints.budget = 15000

    # for step in initial_plan.steps:

    #         if step.tool_name == "search_hotels":

    #          step.tool_name = "search_budget_hotels"

    result = await agent.run(
        user_query=user_query,
        user_id="user_101",
        thread_id="thread_501",
        expected_days=3,
        # initial_plan=initial_plan,
    )

    print("\n========== USER RESPONSE ==========")

    print(result.content)

    print("\n========== AGENT METRICS ==========")

    print("Run ID:", result.run_id)

    print("Business status:", result.status.value)

    print("Reason:", result.reason)

    print("Unique plans:", result.unique_plans)

    print("Replans:", result.replan_count)

    print(
        "Generation retries:",
        result.generation_retries,
    )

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

    print(
        "Estimated cost:",
        result.estimated_cost_usd,
    )

    print(
        "Duration:",
        round(result.duration_ms, 2),
        "ms",
    )

    print("Fallback used:", result.used_fallback)

    print("Error:", result.error)

    print("\n========== PLANNING HISTORY ==========")

    for iteration in result.iterations:

        print("\nIteration:", iteration.iteration)

        print(
            "Fingerprint:",
            iteration.plan_fingerprint[:12],
        )

        print(
            "Trip cost:",
            iteration.validation.total_cost,
        )

        print(
            "Decision:",
            iteration.decision.action.value,
        )

        print(
            "Cumulative tool calls:",
            iteration.cumulative_tool_calls,
        )

        print(
            "Cache hits:",
            iteration.cumulative_cache_hits,
        )

    pipeline = result.response_pipeline

    if pipeline:

        print("\n========== RESPONSE METRICS ==========")

        print("Mode:", pipeline.mode.value)

        print("Accepted:", pipeline.accepted)

        print("Fallback:", pipeline.used_fallback)

        print("Response LLM calls:", pipeline.llm_calls)

        print("Response tokens:", pipeline.total_tokens)

        print(
            "Response duration:",
            round(pipeline.duration_ms, 2),
            "ms",
        )

        if pipeline.deterministic:

            print(
                "Deterministic score:",
                pipeline.deterministic.score,
            )

        optimization = pipeline.optimization

        if optimization:

            print(
                "Optimization status:",
                optimization.status.value,
            )

            print(
                "Optimization attempts:",
                optimization.optimization_count,
            )

            print(
                "Evaluation attempts:",
                optimization.evaluation_count,
            )

            print(
                "Best semantic score:",
                optimization.best_score,
            )

            print(
                "Evaluation and optimization tokens:",
                optimization.total_tokens,
            )

            print(
                "\n========== QUALITY HISTORY =========="
            )

            for iteration in optimization.iterations:

                print(
                    "\nIteration:",
                    iteration.iteration,
                )

                print(
                    "Semantic score:",
                    iteration.evaluation.semantic_score,
                )

                print(
                    "Improvement:",
                    iteration.score_improvement,
                )

                print(
                    "Accepted:",
                    iteration.evaluation.accepted,
                )

                print(
                    "Rejection reasons:",
                    iteration.evaluation.rejection_reasons,
                )


if __name__ == "__main__":
    asyncio.run(main())