from agent_core.providers.base import LLMProvider
from agent_core.providers.models import LLMResponse
from agent_core.providers.pricing import ModelPricing

from agent_core.agent.context import ExecutionContext
from agent_core.agent.policy import ExecutionPolicy


class BudgetExceededError(RuntimeError):
    pass


class BudgetedProvider(LLMProvider):

    def __init__(
        self,
        provider: LLMProvider,
        context: ExecutionContext,
        policy: ExecutionPolicy,
        pricing: ModelPricing | None = None
    ):

        self.provider = provider
        self.context = context
        self.policy = policy
        self.pricing = pricing

    def invoke(
        self,
        messages: list[dict],
        tools: list[dict],
        max_completion_tokens: int | None = None
    ) -> LLMResponse:

        # Pre-execution budget check

        violation = self.policy.check_llm_budget(
            self.context
        )

        if violation:
            raise BudgetExceededError(violation)

        # Calculate permitted output tokens

        limit = self.policy.get_completion_limit(
            self.context
        )

        if max_completion_tokens is not None:

            limit = min(
                limit,
                max_completion_tokens
            )

        # Invoke actual provider

        response = self.provider.invoke(
            messages=messages,
            tools=tools,
            max_completion_tokens=limit
        )

        # Record actual usage

        self.context.record_llm_call(
            response.usage,
            pricing=self.pricing
        )

        return response