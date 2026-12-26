import asyncio

from agent_core.agent.context import ExecutionContext
from agent_core.agent.policy import ExecutionPolicy
from agent_core.config import AgentConfig
from agent_core.tools.executor import ToolExecutor
from agent_core.tools.policy import ToolPermissionPolicy
from agent_core.tools.registry import ToolRegistry

from ..planning.models import (
    ExecutionPlan,
    DynamicAgentResult,
    ReplanAction,
    ReplanConfig,
)

from ..planning.planner import TravelPlanner
from ..planning.replanner import TravelReplanner
from ..planning.validator import TravelPlanValidator

from ..planning.replan_policy import ReplanningPolicy
from ..planning.feasibility import FeasibilityChecker

from ..planning.plan_history import PlanHistory
from ..planning.result_cache import ExecutionResultCache
from ..planning.cached_executor import CachedToolExecutor
from ..planning.async_executor import AsyncPlanExecutor
from ..planning.budgeted_provider import BudgetedProvider

from time import perf_counter

from ..planning.models import ExecutionIteration

from ..planning.generation import GenerationRetrier

from ..planning.exceptions import (
    GenerationRetriesExhausted,
)

from ..planning.budgeted_provider import BudgetExceededError

from ..responses.pipeline import TravelResponsePipeline

from ..evaluation.models import (
    ResponsePipelineConfig,
    ResponsePipelineResult,
)

from agent_core.providers.agent_providers import (
    AgentProviders,
)

from agent_core.providers.base import LLMProvider

class DynamicPlanningAgent:

    def __init__(
        self,
        provider: LLMProvider | AgentProviders,
        registry: ToolRegistry,
        config: AgentConfig,
        replan_config: ReplanConfig,
        max_concurrency: int = 4,
        pricing=None,
        max_generation_retries: int = 1,
        response_config: ResponsePipelineConfig | None = None,
    ):
        self.providers = (
        provider
        if isinstance(provider, AgentProviders)
        else AgentProviders.single(provider)
        )

        self.registry = registry

        self.config = config

        self.replan_config = replan_config

        self.max_concurrency = max_concurrency

        self.pricing = pricing

        self.execution_policy = ExecutionPolicy(config)

        self.permission_policy = ToolPermissionPolicy(
            allowed_tools=config.allowed_tools
        )

        self.replanning_policy = ReplanningPolicy(
            config=replan_config
        )

        self.validator = TravelPlanValidator()

        self.feasibility_checker = FeasibilityChecker()

        self.max_generation_retries = max_generation_retries

        self.response_config = (
        response_config or ResponsePipelineConfig()
        )


    async def run(
        self,
        user_query: str,
        user_id: str | None = None,
        thread_id: str | None = None,
        *,
        initial_plan: ExecutionPlan | None = None,
        expected_days: int = 3,
    ) -> DynamicAgentResult:

        if expected_days < 1:

            raise ValueError(
                "Expected trip duration must be positive."
            )

        context = ExecutionContext(
            user_id=user_id,
            thread_id=thread_id,
        )

        history = PlanHistory()

        replan_count = 0

        last_plan = None
        execution = None
        validation = None
        feasibility = None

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

        def create_budgeted_provider(
        provider: LLMProvider,
    ):

            return BudgetedProvider(
                provider=provider,
                context=context,
                policy=self.execution_policy,
                pricing=self.pricing,
            )
        
        # budgeted_provider = BudgetedProvider(
        #     provider=self.provider,
        #     context=context,
        #     policy=self.execution_policy,
        #     pricing=self.pricing,
        # )
        budgeted_providers = AgentProviders(
    planner=create_budgeted_provider(
        self.providers.planner
    ),

    replanner=create_budgeted_provider(
        self.providers.replanner
    ),

    generator=create_budgeted_provider(
        self.providers.generator
    ),

    evaluator=create_budgeted_provider(
        self.providers.evaluator
    ),

    optimizer=create_budgeted_provider(
        self.providers.optimizer
    ),
)



        planner = TravelPlanner(
            provider=budgeted_providers.planner,
            registry=self.registry,
            allowed_tools=self.config.allowed_tools,
        )

        replanner = TravelReplanner(
            provider=budgeted_providers.replanner,
            registry=self.registry,
            allowed_tools=self.config.allowed_tools,
        )

        response_pipeline = TravelResponsePipeline(
            provider=budgeted_providers.generator,

            evaluator_provider=budgeted_providers.evaluator,

            optimizer_provider=budgeted_providers.optimizer,

            config=self.response_config,
        )

        response_result: ResponsePipelineResult | None = None
        
        tool_executor = ToolExecutor(self.registry)

        cached_executor = CachedToolExecutor(
            executor=tool_executor,
            cache=cache,
            context=context,
            max_tool_calls=self.config.max_tool_calls,
        )

        iterations: list[ExecutionIteration] = []

        retrier = GenerationRetrier(
            max_retries=self.max_generation_retries,
        )


        plan_executor = AsyncPlanExecutor(
            executor=cached_executor,
            policy=self.permission_policy,
            optional_tools=frozenset({"get_weather"}),
            max_concurrency=self.max_concurrency,
        )

        def finish(
        status: ReplanAction,
        reason: str,
        *,
        content: str | None = None,
        error: str | None = None,
        used_fallback: bool = False,
    ) -> DynamicAgentResult:

            return DynamicAgentResult(
                run_id=str(context.run_id),
                status=status,
                reason=reason,
                content=content or reason,
                plan=last_plan,
                execution=execution,
                validation=validation,
                feasibility=feasibility,
                replan_count=replan_count,
                unique_plans=history.total_unique_plans,
                llm_calls=context.llm_calls,
                tool_calls=context.tool_calls,
                logical_tool_requests=(
                    cached_executor.logical_requests
                ),
                cache_hits=cache.stats()["hits"],
                prompt_tokens=context.prompt_tokens,
                completion_tokens=context.completion_tokens,
                total_tokens=context.total_tokens,
                estimated_cost_usd=(
                    context.estimated_cost_usd
                    if context.cost_complete
                    else None
                ),
                usage_complete=context.usage_complete,
                cost_complete=context.cost_complete,
                duration_ms=context.get_duration_ms(),
                generation_retries=retrier.total_retries,
                generation_failures=retrier.failures,
                iterations=iterations,
                error=error,
                used_fallback=used_fallback,
                response_pipeline=response_result,
            )


        print("\n========== AGENT STARTED ==========")

        print("Run ID:", context.run_id)

        if initial_plan is not None:

            current_plan = initial_plan.model_copy(
                deep=True
            )

            try:

                planner._validate_plan(current_plan)

            except ValueError as exc:

                return finish(
                    ReplanAction.STOP,
                    "The supplied execution plan is invalid.",
                    error=str(exc),
                )

        else:

            try:

                current_plan = await retrier.run(
                    operation="initial_planning",
                    function=planner.create_plan,
                    user_query=user_query,
                )

            except GenerationRetriesExhausted as exc:

                return finish(
                    ReplanAction.STOP,
                    "Unable to generate a valid travel plan.",
                    error=str(exc),
                )

            except BudgetExceededError as exc:

                return finish(
                    ReplanAction.STOP,
                    "Planning resource budget exhausted.",
                    error=str(exc),
                )

        while True:
                iteration_started = perf_counter()
                print(
                    f"\n========== ITERATION "
                    f"{replan_count + 1} =========="
                )

                # 1. Check cumulative LLM budget

                budget_violation = (
                    self.execution_policy.check_llm_budget(
                        context
                    )
                )

                if budget_violation:

                    return finish(
                        ReplanAction.STOP,
                        str(budget_violation),
                    )

                # 2. Detect duplicate plans

                if not history.register(current_plan):

                    return finish(
                        ReplanAction.STOP,
                        "Previously attempted execution plan detected.",
                    )

                print(
                    "Unique plans:",
                    history.total_unique_plans,
                )

                # 3. Execute the current plan

                execution = await plan_executor.execute_async(
                    plan=current_plan,
                )

                last_plan = current_plan

                validation = None
                feasibility = None

                # 4. Check tool-call budget rejection

                if cached_executor.budget_exceeded:

                    return finish(
                        ReplanAction.STOP,
                        "Maximum tool-call budget reached.",
                    )

                # 5. Validate business requirements

                validation = self.validator.validate(
                    current_plan,
                    execution,
                )

                print(
                    "Total cost:",
                    validation.total_cost,
                )

                print(
                    "Budget:",
                    validation.budget,
                )

                # 6. Check feasibility

                used_budget_hotel = any(
                    task.tool_name == "search_budget_hotels"
                    and task.result is not None
                    and task.result.success
                    for task in execution.tasks
                )

                feasibility = self.feasibility_checker.check(
                    execution=execution,
                    validation=validation,
                    flight_is_fixed=True,
                    cheapest_options_confirmed=(
                        used_budget_hotel
                        and execution.status != "failed"
                    ),
                )

                print(
                    "Feasibility:",
                    feasibility.feasible,
                )

                # 7. Determine the next action

                decision = self.replanning_policy.evaluate(
                    execution=execution,
                    validation=validation,
                    replan_count=replan_count,
                    feasibility=feasibility,
                )

                print("Decision:", decision.action.value)

                print("Reason:", decision.reason)

                iteration_duration_ms = (
                    perf_counter() - iteration_started
                ) * 1000

                iterations.append(
                    ExecutionIteration(
                        iteration=len(iterations) + 1,

                        plan_fingerprint=(
                            history.get_history()[-1]
                        ),

                        plan=current_plan.model_copy(deep=True),

                        execution=execution.model_copy(deep=True),

                        validation=validation.model_copy(deep=True),

                        feasibility=feasibility.model_copy(deep=True),

                        decision=decision.model_copy(deep=True),

                        cumulative_llm_calls=context.llm_calls,

                        cumulative_tool_calls=context.tool_calls,

                        cumulative_cache_hits=cache.stats()["hits"],

                        cumulative_tokens=context.total_tokens,

                        duration_ms=iteration_duration_ms,
                    )
                )

                # 8. Handle terminal decisions

                if decision.action == ReplanAction.COMPLETE:

                    print(
                        "\n========== RESPONSE PIPELINE =========="
                    )

                    print(
                        "Evaluation mode:",
                        self.response_config.mode.value,
                    )

                    response_result = (
                        await response_pipeline.run(
                            user_query=user_query,
                            execution=execution,
                            validation=validation,
                            context=context,
                            expected_days=expected_days,
                        )
                    )

                    return finish(
                        status=ReplanAction.COMPLETE,

                        reason=decision.reason,

                        content=response_result.content,

                        error=response_result.error,

                        used_fallback=(
                            response_result.used_fallback
                        ),
                    )
                    
                if decision.action in (
                    ReplanAction.STOP,
                    ReplanAction.CLARIFY,
                ):

                    return finish(
                        decision.action,
                        decision.reason,
                    )

                # 9. Check whether another attempt is allowed

                if replan_count >= self.replan_config.max_replans:

                    return finish(
                        ReplanAction.STOP,
                        "Maximum replanning attempts reached.",
                    )

                if context.tool_calls >= self.config.max_tool_calls:

                    return finish(
                        ReplanAction.STOP,
                        "No remaining tool-call budget.",
                    )

                # 10. Increment replanning counter

                replan_count += 1

                print(
                    f"\nGenerating revised plan "
                    f"{replan_count}/"
                    f"{self.replan_config.max_replans}"
                )

                # 11. Generate revised plan

                try:

                    current_plan = await retrier.run(
                        operation="replanning",
                        function=replanner.create_revised_plan,

                        user_query=user_query,

                        previous_plan=current_plan,

                        execution=execution,

                        validation=validation,

                        decision=decision,
                    )

                except GenerationRetriesExhausted as exc:

                    return finish(
                        ReplanAction.STOP,
                        "Unable to generate a valid revised plan.",
                        error=str(exc),
                    )

                except BudgetExceededError as exc:

                    return finish(
                        ReplanAction.STOP,
                        "Replanning resource budget exhausted.",
                        error=str(exc),
                    )