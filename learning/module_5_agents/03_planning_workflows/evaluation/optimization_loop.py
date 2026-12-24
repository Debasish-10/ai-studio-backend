import asyncio

from agent_core.agent.context import ExecutionContext

from ..planning.models import (
    PlanExecutionResult,
    BusinessValidation,
)

from ..planning.budgeted_provider import (
    BudgetExceededError,
)

from .models import (
    TravelResponseDraft,
    OptimizationConfig,
    OptimizationStatus,
    OptimizationIteration,
    OptimizationResult,
)

from .hybrid_evaluator import HybridTravelEvaluator

from .response_optimizer import (
    TravelResponseOptimizer,
    ResponseOptimizationError,
)

from .response_history import ResponseHistory


class ResponseOptimizationLoop:

    def __init__(
        self,
        evaluator: HybridTravelEvaluator,
        optimizer: TravelResponseOptimizer,
        config: OptimizationConfig,
    ):

        self.evaluator = evaluator

        self.optimizer = optimizer

        self.config = config

    async def run(
        self,
        user_query: str,
        initial_draft: TravelResponseDraft,
        execution: PlanExecutionResult,
        validation: BusinessValidation,
        context: ExecutionContext,
        expected_days: int,
    ) -> OptimizationResult:

        history = ResponseHistory()

        current_draft = initial_draft.model_copy(
            deep=True
        )

        iterations: list[OptimizationIteration] = []

        optimization_count = 0

        evaluation_count = 0

        no_improvement_count = 0

        best_draft = None

        best_score = None

        previous_score = None

        starting_llm_calls = context.llm_calls

        starting_tokens = context.total_tokens

        starting_cost = context.estimated_cost_usd

        def finish(
        status: OptimizationStatus,
        reason: str,
        *,
        final_draft: TravelResponseDraft | None = None,
        error: str | None = None,
    ) -> OptimizationResult:

            phase_cost = None

            if (
                context.cost_complete
                and context.estimated_cost_usd is not None
                and starting_cost is not None
            ):

                phase_cost = (
                    context.estimated_cost_usd
                    - starting_cost
                )

            return OptimizationResult(
                status=status,

                accepted=(
                    status == OptimizationStatus.ACCEPTED
                ),

                reason=reason,

                final_draft=final_draft,

                best_draft=best_draft,

                best_score=best_score,

                optimization_count=optimization_count,

                evaluation_count=evaluation_count,

                iterations=iterations,

                llm_calls=(
                    context.llm_calls
                    - starting_llm_calls
                ),

                total_tokens=(
                    context.total_tokens
                    - starting_tokens
                ),

                estimated_cost_usd=phase_cost,

                error=error,
            )

        while True:

            print(
                f"\n========== EVALUATION "
                f"{evaluation_count + 1} =========="
            )

            # 1. Check duplicate responses

            if not history.register(current_draft):

                return finish(
                    OptimizationStatus.DUPLICATE_RESPONSE,
                    "Previously evaluated response detected.",
                )

            # 2. Evaluate the current draft

            try:

                evaluation = await asyncio.to_thread(
                    self.evaluator.evaluate,
                    user_query=user_query,
                    draft=current_draft,
                    execution=execution,
                    validation=validation,
                    expected_days=expected_days,
                )

            except BudgetExceededError as exc:

                return finish(
                    OptimizationStatus.BUDGET_EXCEEDED,
                    "Evaluation budget exhausted.",
                    error=str(exc),
                )

            evaluation_count += 1

            print(
                "Deterministic score:",
                evaluation.deterministic.score,
            )

            print(
                "Semantic score:",
                evaluation.semantic_score,
            )

            print(
                "Accepted:",
                evaluation.accepted,
            )

            # 3. Calculate improvement

            score = evaluation.semantic_score

            improvement = None

            if (
                previous_score is not None
                and score is not None
            ):

                improvement = score - previous_score

            # 4. Record the iteration

            iterations.append(
                OptimizationIteration(
                    iteration=evaluation_count,

                    draft=current_draft.model_copy(
                        deep=True
                    ),

                    fingerprint=history.fingerprint(
                        current_draft
                    ),

                    evaluation=evaluation.model_copy(
                        deep=True
                    ),

                    score_improvement=improvement,

                    cumulative_llm_calls=context.llm_calls,

                    cumulative_tokens=context.total_tokens,
                )
            )

            # 5. Stop if evaluation itself failed

            if evaluation.evaluation_error:

                return finish(
                    OptimizationStatus.EVALUATION_FAILED,
                    "Unable to evaluate the response safely.",
                    error=evaluation.evaluation_error,
                )

                    # 6. Track the highest semantic score

            if score is not None:

                if (
                    best_score is None
                    or score > best_score
                ):

                    best_score = score

                    best_draft = current_draft.model_copy(
                        deep=True
                    )

            # 7. Return an accepted response

            if evaluation.accepted:

                return finish(
                    OptimizationStatus.ACCEPTED,
                    "Response passed quality evaluation.",
                    final_draft=current_draft.model_copy(
                        deep=True
                    ),
                )

                    # 8. Check quality improvement

            if improvement is not None:

                if (
                    improvement
                    < self.config.minimum_score_improvement
                ):

                    no_improvement_count += 1

                else:

                    no_improvement_count = 0

            else:

                no_improvement_count = 0

            if (
                no_improvement_count
                >= self.config.max_consecutive_no_improvement
            ):

                return finish(
                    OptimizationStatus.NO_IMPROVEMENT,
                    "Repeated optimization attempts did not "
                    "produce meaningful improvement.",
                )

            previous_score = score

                    # 9. Check optimization limit

            if (
                optimization_count
                >= self.config.max_optimizations
            ):

                return finish(
                    OptimizationStatus.MAX_OPTIMIZATIONS,
                    "Maximum optimization attempts reached.",
                )

            # 10. Generate an improved response

            optimization_count += 1

            print(
                f"\nOptimizing response "
                f"{optimization_count}/"
                f"{self.config.max_optimizations}"
            )

            try:

                current_draft = await asyncio.to_thread(
                    self.optimizer.optimize,
                    user_query=user_query,
                    draft=current_draft,
                    evaluation=evaluation,
                    execution=execution,
                    validation=validation,
                )

            except BudgetExceededError as exc:

                return finish(
                    OptimizationStatus.BUDGET_EXCEEDED,
                    "Optimization budget exhausted.",
                    error=str(exc),
                )

            except ResponseOptimizationError as exc:

                return finish(
                    OptimizationStatus.OPTIMIZATION_FAILED,
                    "Unable to generate an improved response.",
                    error=str(exc),
                )