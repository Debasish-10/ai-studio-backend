import json

from agent_core.tools.executor import ToolExecutor
from agent_core.tools.models import ToolResult
from agent_core.tools.policy import ToolPermissionPolicy


class TracingToolExecutor(ToolExecutor):

    def execute(
        self,
        tool_name: str,
        raw_arguments: str,
        policy: ToolPermissionPolicy
    ) -> ToolResult:

        print("\n" + "=" * 50)

        print("ACTION:", tool_name)

        print("ARGUMENTS:", raw_arguments)

        result = super().execute(
            tool_name=tool_name,
            raw_arguments=raw_arguments,
            policy=policy
        )

        print("OBSERVATION:")

        print(result.model_dump_json(indent=2))

        return result