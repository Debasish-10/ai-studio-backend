from pydantic import BaseModel, Field


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: str


class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class LLMResponse(BaseModel):
    content: str | None = None

    tool_calls: list[ToolCall] = Field(
        default_factory=list
    )

    usage: TokenUsage | None = None

    finish_reason: str | None = None

    def to_assistant_message(self) -> dict:

        message = {
            "role": "assistant",
            "content": self.content
        }

        if self.tool_calls:
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": call.arguments
                    }
                }
                for call in self.tool_calls
            ]

        return message