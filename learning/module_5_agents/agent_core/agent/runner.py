import logging

from ..config import AgentConfig
from .models import AgentResult
from ..providers.base import LLMProvider
from ..tools.registry import ToolRegistry
from ..tools.executor import ToolExecutor
from .context import ExecutionContext
from ..tools.policy import ToolPermissionPolicy
from .policy import ExecutionPolicy
from ..providers.pricing import ModelPricing


logger = logging.getLogger(__name__)


class AgentRunner:

    def __init__(
        self,
        provider: LLMProvider,
        registry: ToolRegistry,
        executor: ToolExecutor,
        config: AgentConfig,
        pricing: ModelPricing | None = None
    ):
        self.provider = provider
        self.registry = registry
        self.executor = executor
        self.config = config

        self.pricing = pricing

        self.execution_policy = ExecutionPolicy(config)

        if config.max_cost_usd is not None and pricing is None:
            raise ValueError(
                "Cost budget requires model pricing"
            )

    def _build_result(
    self,
    context: ExecutionContext,
    status: str,
    content: str | None = None,
    error: str | None = None,
    finish_reason: str | None = None
) -> AgentResult:

        return AgentResult(
            agent_name=self.config.name,
            run_id=context.run_id,
            status=status,
            content=content,
            error=error,
            finish_reason=finish_reason,

            tool_rounds=context.tool_rounds,
            tool_calls=context.tool_calls,
            llm_calls=context.llm_calls,

            prompt_tokens=context.prompt_tokens,
            completion_tokens=context.completion_tokens,
            total_tokens=context.total_tokens,

            usage_complete=context.usage_complete,
            estimated_cost_usd=context.estimated_cost_usd,
            cost_complete=context.cost_complete,

            duration_ms=context.get_duration_ms()
        )

    def run(
    self,
    user_query: str,
    user_id: str | None = None,
    thread_id: str | None = None
) -> AgentResult:

        context = ExecutionContext(
            user_id=user_id,
            thread_id=thread_id
        )

        context.add_message({
            "role": "system",
            "content": self.config.system_prompt
        })

        context.add_message({
            "role": "user",
            "content": user_query
        })


        policy = ToolPermissionPolicy(
        allowed_tools=self.config.allowed_tools
        )

        tool_schemas = self.registry.get_schemas(
        allowed_tools=policy.allowed_tools
        )

        try:

            while True:

                # 1. Pre-execution budget check
                violation = self.execution_policy.check_llm_budget(
                    context
                )

                if violation:
                    return self._build_result(
                        context,
                        status="limit_reached",
                        error=violation
                    )

                # 2. Determine maximum completion tokens
                completion_limit = (
                    self.execution_policy.get_completion_limit(
                        context
                    )
                )

                # 3. Invoke LLM
                response = self.provider.invoke(
                    messages=context.messages,
                    tools=tool_schemas,
                    max_completion_tokens=completion_limit
                )

                # 4. Record actual resource consumption
                context.record_llm_call(
                    response.usage,
                    pricing=self.pricing
                )

                # 5. Handle truncated responses
                if response.finish_reason == "length":

                    return self._build_result(
                        context,
                        status="incomplete",
                        content=response.content,
                        finish_reason=response.finish_reason,
                        error="LLM response was truncated"
                    )

                # 6. Handle final response
                if not response.tool_calls:

                    if response.finish_reason != "stop":

                        return self._build_result(
                            context,
                            status="failed",
                            content=response.content,
                            finish_reason=response.finish_reason,
                            error="Unexpected finish reason"
                        )

                    context.add_message(
                        response.to_assistant_message()
                    )

                    return self._build_result(
                        context,
                        status="completed",
                        content=response.content,
                        finish_reason=response.finish_reason
                    )

                # 7. Reject abnormal tool-call responses
                if response.finish_reason != "tool_calls":

                    return self._build_result(
                        context,
                        status="failed",
                        finish_reason=response.finish_reason,
                        error="Unexpected tool-call finish reason"
                    )

                # 8. Post-execution budget check
                violation = self.execution_policy.check_llm_budget(
                    context
                )

                if violation:

                    return self._build_result(
                        context,
                        status="limit_reached",
                        error=violation
                    )

                # 9. Check requested tool batch
                violation = self.execution_policy.check_tool_budget(
                    context,
                    requested_calls=len(response.tool_calls)
                )

                if violation:

                    return self._build_result(
                        context,
                        status="limit_reached",
                        error=violation
                    )

                # 10. Append assistant tool request
                context.add_message(
                    response.to_assistant_message()
                )

                # 11. Execute requested tools
                for tool_call in response.tool_calls:

                    context.record_tool_call()

                    result = self.executor.execute(
                        tool_name=tool_call.name,
                        raw_arguments=tool_call.arguments,
                        policy=policy
                    )

                    context.add_message({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result.model_dump_json()
                    })

                context.record_tool_round()

        except Exception:

            logger.exception(
                "Agent execution failed: run_id=%s",
                context.run_id
            )

            return self._build_result(
                context,
                status="failed",
                error="Agent execution failed"
            )
