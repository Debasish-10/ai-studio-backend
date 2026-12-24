import asyncio
import os

from dotenv import load_dotenv
from groq import Groq

from agent_core.agent.context import ExecutionContext

from agent_core.agent.policy import ExecutionPolicy

from agent_core.providers.groq_provider import (
    GroqProvider,
)

from .agents.react_agent import (
    create_travel_agent_config,
)

from .planning.budgeted_provider import BudgetedProvider

from .evaluation.models import (
    EvaluationPolicy,
    OptimizationConfig,
)

from .evaluation.deterministic_evaluator import (
    DeterministicTravelEvaluator,
)

from .evaluation.llm_evaluator import (
    LLMTravelEvaluator,
)

from .evaluation.hybrid_evaluator import (
    HybridTravelEvaluator,
)

from .evaluation.response_optimizer import (
    TravelResponseOptimizer,
)

from .evaluation.optimization_loop import (
    ResponseOptimizationLoop,
)

from .evaluation_fixtures import (
    create_evaluation_fixture,
)
from unittest.mock import patch

from .evaluation.response_optimizer import (
    ResponseOptimizationError,
)


load_dotenv()


async def main():

    provider = GroqProvider(
        client=Groq(),
        model=os.environ["GROQ_MODEL"],
    )

    context = ExecutionContext(
        user_id="user_101",
        thread_id="thread_501",
    )

    agent_config = create_travel_agent_config()

    budgeted_provider = BudgetedProvider(
        provider=provider,
        context=context,
        policy=ExecutionPolicy(agent_config),
        pricing=None,
    )

    optimization_config = OptimizationConfig(
        max_optimizations=2,
        max_consecutive_no_improvement=2,
        minimum_score_improvement=4,
    )

    evaluator = HybridTravelEvaluator(
        deterministic_evaluator=(
            DeterministicTravelEvaluator()
        ),

        llm_evaluator=LLMTravelEvaluator(
            provider=budgeted_provider,
        ),

        policy=EvaluationPolicy(),
    )

    optimizer = TravelResponseOptimizer(
        provider=budgeted_provider,
        config=optimization_config,
    )

    optimization_loop = ResponseOptimizationLoop(
        evaluator=evaluator,
        optimizer=optimizer,
        config=optimization_config,
    )

    user_query, valid_draft, execution, validation = (
        create_evaluation_fixture()
    )

    draft = valid_draft.model_copy(deep=True)

    draft.total_cost = 10000

    # result = await optimization_loop.run(
    #     user_query=user_query,
    #     initial_draft=draft,
    #     execution=execution,
    #     validation=validation,
    #     context=context,
    #     expected_days=3,
    # )

    with patch.object(
        TravelResponseOptimizer,
        "optimize",
        side_effect=ResponseOptimizationError(
            "Simulated invalid optimizer JSON."
        ),
    ):

        result = await optimization_loop.run(
            user_query=user_query,
            initial_draft=draft,
            execution=execution,
            validation=validation,
            context=context,
            expected_days=3,
        )

    print("\n========== FINAL RESULT ==========")

    print("Status:", result.status.value)

    print("Accepted:", result.accepted)

    print("Reason:", result.reason)

    print("Best score:", result.best_score)

    print(
        "Optimization attempts:",
        result.optimization_count,
    )

    print(
        "Evaluation attempts:",
        result.evaluation_count,
    )

    print("LLM calls:", result.llm_calls)

    print("Total tokens:", result.total_tokens)

    print("Estimated cost:", result.estimated_cost_usd)

    if result.error:

        print("Error:", result.error)

    if result.final_draft:

        print("\n========== APPROVED DRAFT ==========")

        print(
            result.final_draft.model_dump_json(
                indent=2
            )
        )

    print("\n========== OPTIMIZATION HISTORY ==========")

    for iteration in result.iterations:

        print(f"\nIteration {iteration.iteration}")

        print(
            "Fingerprint:",
            iteration.fingerprint[:12],
        )

        print(
            "Deterministic score:",
            iteration.evaluation.deterministic.score,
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

        print(
            "Cumulative tokens:",
            iteration.cumulative_tokens,
        )


if __name__ == "__main__":
    asyncio.run(main())