import json
import logging

from pydantic import ValidationError

from tools.registry import ToolRegistry
from tools.models import ToolResult
from tools.policy import ToolPermissionPolicy


logger = logging.getLogger(__name__)


class ToolExecutor:

    def __init__(self, registry: ToolRegistry):
        self.registry = registry

    def execute(
        self,
        tool_name: str,
        raw_arguments: str,
        policy: ToolPermissionPolicy
    ) -> ToolResult:

        # 1. Check permission
        if not policy.is_allowed(tool_name):

            return ToolResult(
                tool_name=tool_name,
                success=False,
                error="Tool execution is not permitted",
                error_code="TOOL_ACCESS_DENIED"
            )

        # 2. Retrieve registered tool
        tool = self.registry.get(tool_name)

        if tool is None:

            return ToolResult(
                tool_name=tool_name,
                success=False,
                error="Unknown tool",
                error_code="TOOL_NOT_FOUND"
            )


        # 3. Parse JSON arguments
        try:
            arguments = json.loads(raw_arguments)

        except json.JSONDecodeError:
            return ToolResult(
                tool_name=tool_name,
                success=False,
                error="Invalid JSON arguments",
                error_code="INVALID_JSON"
            )

        # 4. Validate arguments
        try:
            validated_args = (
                tool.args_model.model_validate(arguments)
            )

        except ValidationError as e:
            return ToolResult(
                tool_name=tool_name,
                success=False,
                error=str(e),
                error_code="VALIDATION_ERROR"
            )

        # 5. Execute actual function
        try:
            result = tool.function(
                **validated_args.model_dump()
            )

            # Handle existing tool business errors
            if isinstance(result, dict) and "error" in result:
                return ToolResult(
                    tool_name=tool_name,
                    success=False,
                    error=str(result["error"]),
                    error_code="TOOL_ERROR"
                )

            return ToolResult(
                tool_name=tool_name,
                success=True,
                data=result
            )

        except Exception:
            logger.exception("Tool execution failed: %s", tool_name)

            return ToolResult(
                tool_name=tool_name,
                success=False,
                error="Tool execution failed",
                error_code="EXECUTION_ERROR"
            )