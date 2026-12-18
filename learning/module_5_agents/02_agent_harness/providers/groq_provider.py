from groq import Groq

from providers.base import LLMProvider
from providers.models import (
    LLMResponse,
    ToolCall,
    TokenUsage
)


class GroqProvider(LLMProvider):

    def __init__(
        self,
        client: Groq,
        model: str
    ):
        self.client = client
        self.model = model

    def invoke(
        self,
        messages: list[dict],
        tools: list[dict],
        max_completion_tokens: int | None = None
    ) -> LLMResponse:

        request = {
            "model": self.model,
            "messages": messages
        }

        if tools:
            request["tools"] = tools
            request["tool_choice"] = "auto"

        if max_completion_tokens is not None:
                request["max_completion_tokens"] = (
                    max_completion_tokens
                )
        
        response = (
            self.client.chat.completions.create(
                **request
            )
        )

        choice = response.choices[0]
        message = choice.message

        tool_calls = [
            ToolCall(
                id=call.id,
                name=call.function.name,
                arguments=call.function.arguments
            )
            for call in (message.tool_calls or [])
        ]

        usage = None

        if response.usage:
            usage = TokenUsage(
                prompt_tokens=response.usage.prompt_tokens,
                completion_tokens=response.usage.completion_tokens,
                total_tokens=response.usage.total_tokens
            )

        return LLMResponse(
            content=message.content,
            tool_calls=tool_calls,
            usage=usage,
            finish_reason=choice.finish_reason
        )