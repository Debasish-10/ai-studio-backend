import json

from copy import deepcopy
from threading import Lock
from typing import Any

from agent_core.tools.models import ToolResult


class ExecutionResultCache:

    def __init__(
        self,
        cacheable_tools: frozenset[str],
    ):
        self.cacheable_tools = cacheable_tools

        self._results: dict[str, ToolResult] = {}

        self._lock = Lock()

        self.hits = 0
        self.misses = 0

    def is_cacheable(
        self,
        tool_name: str,
    ) -> bool:

        return tool_name in self.cacheable_tools

    def _build_key(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> str:

        return json.dumps(
            {
                "tool_name": tool_name,
                "arguments": arguments,
            },
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )

    def get(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> ToolResult | None:

        if not self.is_cacheable(tool_name):
            return None

        key = self._build_key(
            tool_name,
            arguments,
        )

        with self._lock:

            result = self._results.get(key)

            if result is None:
                self.misses += 1
                return None

            self.hits += 1

            return deepcopy(result)

    def set(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        result: ToolResult,
    ) -> None:

        if not self.is_cacheable(tool_name):
            return

        if not result.success:
            return

        key = self._build_key(
            tool_name,
            arguments,
        )

        with self._lock:
            self._results[key] = deepcopy(result)

    def stats(self) -> dict:

        with self._lock:

            return {
                "hits": self.hits,
                "misses": self.misses,
                "entries": len(self._results),
            }