import json

from threading import Lock

from agent_core.agent.context import ExecutionContext
from agent_core.tools.executor import ToolExecutor
from agent_core.tools.models import ToolResult
from agent_core.tools.policy import ToolPermissionPolicy

from .result_cache import ExecutionResultCache


class CachedToolExecutor:

    def __init__(
        self,
        executor: ToolExecutor,
        cache: ExecutionResultCache,
        context: ExecutionContext | None = None,
        max_tool_calls: int | None = None,
    ):
        self.executor = executor
        self.cache = cache

        self.context = context
        self.max_tool_calls = max_tool_calls

        self._lock = Lock()

        self.actual_tool_calls = 0
        self.logical_requests = 0
        self.budget_exceeded = False

    def _reserve_tool_call(self) -> bool:

        with self._lock:

            consumed = (
                self.context.tool_calls
                if self.context is not None
                else self.actual_tool_calls
            )

            if (
                self.max_tool_calls is not None
                and consumed >= self.max_tool_calls
            ):
                self.budget_exceeded = True
                return False

            if self.context is not None:
                self.context.record_tool_call()

            self.actual_tool_calls += 1

            return True

    def execute(
        self,
        tool_name: str,
        raw_arguments: str,
        policy: ToolPermissionPolicy,
    ) -> ToolResult:

        with self._lock:
            self.logical_requests += 1

        if tool_name not in policy.allowed_tools:

            return self.executor.execute(
                tool_name=tool_name,
                raw_arguments=raw_arguments,
                policy=policy,
            )

        try:
            arguments = json.loads(raw_arguments)

        except (json.JSONDecodeError, TypeError):

            return self.executor.execute(
                tool_name=tool_name,
                raw_arguments=raw_arguments,
                policy=policy,
            )

        if not isinstance(arguments, dict):

            return self.executor.execute(
                tool_name=tool_name,
                raw_arguments=raw_arguments,
                policy=policy,
            )

        cached_result = self.cache.get(
            tool_name=tool_name,
            arguments=arguments,
        )

        if cached_result is not None:

            print(f"[CACHE HIT] {tool_name}")

            return cached_result

        if not self._reserve_tool_call():

            return ToolResult(
                tool_name=tool_name,
                success=False,
                data=None,
                error="Maximum tool-call budget reached.",
                error_code="TOOL_BUDGET_EXCEEDED",
            )

        print(f"[EXECUTE] {tool_name}")

        result = self.executor.execute(
            tool_name=tool_name,
            raw_arguments=raw_arguments,
            policy=policy,
        )

        self.cache.set(
            tool_name=tool_name,
            arguments=arguments,
            result=result,
        )

        return result