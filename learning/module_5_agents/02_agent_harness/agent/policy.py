from config import AgentConfig
from agent.context import ExecutionContext


class ExecutionPolicy:

    def __init__(self, config: AgentConfig):
        self.config = config

    def check_llm_budget(
        self,
        context: ExecutionContext
    ) -> str | None:

        if not context.usage_complete:
            return "Token usage unavailable"

        if context.total_tokens >= self.config.max_total_tokens:
            return "Maximum token budget reached"

        if self.config.max_cost_usd is not None:

            if not context.cost_complete:
                return "Cost information unavailable"

            if (
                context.estimated_cost_usd
                >= self.config.max_cost_usd
            ):
                return "Maximum cost budget reached"

        return None

    def check_tool_budget(
        self,
        context: ExecutionContext,
        requested_calls: int
    ) -> str | None:

        if (
            context.tool_rounds
            >= self.config.max_tool_rounds
        ):
            return "Maximum tool rounds reached"

        if (
            context.tool_calls + requested_calls
            > self.config.max_tool_calls
        ):
            return "Maximum tool calls reached"

        return None

    def get_completion_limit(
        self,
        context: ExecutionContext
    ) -> int:

        remaining_tokens = (
            self.config.max_total_tokens
            - context.total_tokens
        )

        return max(
            0,
            min(
                self.config.max_completion_tokens,
                remaining_tokens
            )
        )