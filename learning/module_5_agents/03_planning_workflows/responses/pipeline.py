import asyncio

from time import perf_counter

from agent_core.agent.context import ExecutionContext

from ..planning.models import (
    PlanExecutionResult,
    BusinessValidation,
)

from ..planning.budgeted_provider import (
    BudgetExceededError,
)

from ..planning.response_generator import (
    TravelResponseGenerator,
)

from ..evaluation.models import (
    EvaluationMode,
    ResponsePipelineConfig,
    ResponsePipelineResult,
)

from ..evaluation.deterministic_evaluator import (
    DeterministicTravelEvaluator,
)

from ..evaluation.llm_evaluator import (
    LLMTravelEvaluator,
)

from ..evaluation.hybrid_evaluator import (
    HybridTravelEvaluator,
)

from ..evaluation.response_optimizer import (
    TravelResponseOptimizer,
)

from ..evaluation.optimization_loop import (
    ResponseOptimizationLoop,
)

from .draft_generator import (
    TravelDraftGenerator,
    DraftGenerationError,
)

from .renderer import TravelResponseRenderer


class TravelResponsePipeline:

    def __init__(
        self,
        provider,
        config: ResponsePipelineConfig,
        *,
        evaluator_provider=None,
        optimizer_provider=None,
    ):

        self.provider = provider

        self.config = config

        self.evaluator_provider = (
            evaluator_provider
            if evaluator_provider is not None
            else provider
        )

        self.optimizer_provider = (
            optimizer_provider
            if optimizer_provider is not None
            else provider
        )

        self.generator = TravelDraftGenerator(
            provider=provider,
            max_completion_tokens=(
                config.draft_completion_tokens
            ),
        )

        self.deterministic = (
            DeterministicTravelEvaluator()
        )

        self.renderer = TravelResponseRenderer()

    def _build_optimization_loop(
        self,
    ) -> ResponseOptimizationLoop:

        optimization_config = (
            self.config.optimization_config
        )

        if self.config.mode == EvaluationMode.HYBRID:

            optimization_config = (
                optimization_config.model_copy(
                    update={
                        "max_optimizations": 0,
                    }
                )
            )

        evaluator = HybridTravelEvaluator(
            deterministic_evaluator=self.deterministic,

           llm_evaluator=LLMTravelEvaluator(
            provider=self.evaluator_provider,
            ),

            policy=self.config.evaluation_policy,
        )

        optimizer = TravelResponseOptimizer(
            provider=self.optimizer_provider,
            config=optimization_config,
        )

        return ResponseOptimizationLoop(
            evaluator=evaluator,
            optimizer=optimizer,
            config=optimization_config,
        )

    async def run(
        self,
        user_query: str,
        execution: PlanExecutionResult,
        validation: BusinessValidation,
        context: ExecutionContext,
        expected_days: int,
    ) -> ResponsePipelineResult:

        started = perf_counter()

        starting_calls = context.llm_calls

        starting_tokens = context.total_tokens

        initial_draft = None

        deterministic_result = None

        optimization_result = None

        def finish(
            *,
            accepted: bool,
            content: str,
            final_draft=None,
            used_fallback: bool = False,
            error: str | None = None,
        ) -> ResponsePipelineResult:

            return ResponsePipelineResult(
                mode=self.config.mode,

                accepted=accepted,

                content=content,

                initial_draft=initial_draft,

                final_draft=final_draft,

                deterministic=deterministic_result,

                optimization=optimization_result,

                used_fallback=used_fallback,

                error=error,

                llm_calls=(
                    context.llm_calls
                    - starting_calls
                ),

                total_tokens=(
                    context.total_tokens
                    - starting_tokens
                ),

                duration_ms=(
                    perf_counter() - started
                ) * 1000,
            )

        def fallback(
            reason: str,
        ) -> ResponsePipelineResult:

            content = TravelResponseGenerator.fallback(
                validation
            )

            return finish(
                accepted=False,
                content=content,
                used_fallback=True,
                error=reason,
            )

        try:

            initial_draft = await asyncio.to_thread(
                self.generator.generate,
                user_query=user_query,
                execution=execution,
                validation=validation,
                expected_days=expected_days,
            )

        except (
            DraftGenerationError,
            BudgetExceededError,
            TimeoutError,
        ) as exc:

            return fallback(str(exc))

        if self.config.mode == EvaluationMode.DETERMINISTIC:

            deterministic_result = (
                self.deterministic.evaluate(
                    draft=initial_draft,
                    execution=execution,
                    validation=validation,
                    expected_days=expected_days,
                )
            )

            if not deterministic_result.passed:

                return fallback(
                    "Response failed deterministic evaluation."
                )

            content = self.renderer.render(
                initial_draft
            )

            return finish(
                accepted=True,
                content=content,
                final_draft=initial_draft,
            )

        optimization_loop = (
            self._build_optimization_loop()
        )

        try:

            optimization_result = (
                await optimization_loop.run(
                    user_query=user_query,
                    initial_draft=initial_draft,
                    execution=execution,
                    validation=validation,
                    context=context,
                    expected_days=expected_days,
                )
            )

        except (
            BudgetExceededError,
            TimeoutError,
        ) as exc:

            return fallback(str(exc))

        if optimization_result.iterations:

            deterministic_result = (
                optimization_result
                .iterations[-1]
                .evaluation
                .deterministic
            )

        if (
            optimization_result.accepted
            and optimization_result.final_draft is not None
        ):

            approved_draft = (
                optimization_result.final_draft
            )

            content = self.renderer.render(
                approved_draft
            )

            return finish(
                accepted=True,
                content=content,
                final_draft=approved_draft,
            )

        return fallback(
            optimization_result.error
            or optimization_result.reason
        )