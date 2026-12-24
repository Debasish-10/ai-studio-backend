import time

from agent_core.tools.executor import ToolExecutor

from agent_core.tools.models import ToolResult

from agent_core.tools.policy import (
    ToolPermissionPolicy
)


class SimulatedToolExecutor(ToolExecutor):

    DELAYS = {
        "search_flights": 2,
        "search_hotels": 3,
        "search_budget_hotels": 2,
        "get_weather": 10,
        "get_attractions": 2,
        "calculate_trip_cost": 0.1
    }

    def execute(
        self,
        tool_name: str,
        raw_arguments: str,
        policy: ToolPermissionPolicy
    ) -> ToolResult:

        delay = self.DELAYS.get(tool_name, 0)

        if policy.is_allowed(tool_name):

            print(f"Started: {tool_name}")

            time.sleep(delay)

        result = super().execute(
            tool_name=tool_name,
            raw_arguments=raw_arguments,
            policy=policy
        )

        print(f"Finished: {tool_name}")

        return result