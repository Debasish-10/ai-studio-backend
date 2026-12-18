from dataclasses import dataclass
from typing import Callable
from pydantic import BaseModel


@dataclass
class ToolDefinition:
    name: str
    description: str
    function: Callable
    args_model: type[BaseModel]

    def to_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": (
                    self.args_model.model_json_schema()
                )
            }
        }



class ToolRegistry:

    def __init__(self):
        self._tools: dict[str, ToolDefinition] = {}

    def register(self, tool: ToolDefinition) -> None:
        if tool.name in self._tools:
            raise ValueError(
                f"Tool already registered: {tool.name}"
            )

        self._tools[tool.name] = tool

    def get(self, name: str) -> ToolDefinition | None:
        return self._tools.get(name)

    def get_schemas(
        self,
        allowed_tools: frozenset[str] | None = None
    ) -> list[dict]:

        return [
            tool.to_schema()
            for tool in self._tools.values()
            if (
                allowed_tools is None
                or tool.name in allowed_tools
            )
        ]

    def list_tools(self) -> list[str]:
        return list(self._tools.keys())