from abc import abstractmethod
from typing import Any

from .base import LLMProvider

from .models import (
    LLMResponse,
    ToolCall,
    TokenUsage,
)


class OpenAICompatibleProvider(LLMProvider):

    def __init__(
        self,
        client: Any,
        model: str,
    ):

        self.client = client
        self.model = model

    @abstractmethod
    def _completion_parameter(self) -> str:
        pass

    def _build_request(
        self,
        messages: list[dict],
        tools: list[dict],
        max_completion_tokens: int | None = None,
    ) -> dict:

        request = {
            "model": self.model,
            "messages": messages,
        }

        if tools:

            request["tools"] = tools

            request["tool_choice"] = "auto"

        if max_completion_tokens is not None:

            if max_completion_tokens <= 0:

                raise ValueError(
                    "Completion token limit must be positive."
                )

            parameter = self._completion_parameter()

            request[parameter] = max_completion_tokens

        return request


    def _normalize_tool_calls(
        self,
        message: Any,
    ) -> list[ToolCall]:

        normalized_calls = []

        for call in message.tool_calls or []:

            normalized_calls.append(
                ToolCall(
                    id=call.id,
                    name=call.function.name,
                    arguments=call.function.arguments,
                )
            )

        return normalized_calls


    def _normalize_usage(
        self,
        usage: Any,
    ) -> TokenUsage | None:

        if usage is None:
            return None

        prompt_tokens = getattr(
            usage,
            "prompt_tokens",
            None,
        )

        completion_tokens = getattr(
            usage,
            "completion_tokens",
            None,
        )

        total_tokens = getattr(
            usage,
            "total_tokens",
            None,
        )

        if (
            prompt_tokens is None
            or completion_tokens is None
            or total_tokens is None
        ):
            return None

        return TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )


    def _normalize_response(
        self,
        response: Any,
    ) -> LLMResponse:

        if not response.choices:

            raise ValueError(
                "Provider returned no response choices."
            )

        choice = response.choices[0]

        message = choice.message

        tool_calls = self._normalize_tool_calls(
            message
        )

        usage = self._normalize_usage(
            response.usage
        )

        assistant_message = None

        if tool_calls:

            raw_message = message.model_dump(
                exclude_none=True
            )

            assistant_message = {
                "role": "assistant",
                "content": message.content,
                "tool_calls": raw_message["tool_calls"],
            }

        return LLMResponse(
            content=message.content,

            tool_calls=tool_calls,

            usage=usage,

            finish_reason=choice.finish_reason,

            assistant_message=assistant_message,
        )


    def invoke(
        self,
        messages: list[dict],
        tools: list[dict],
        max_completion_tokens: int | None = None,
    ) -> LLMResponse:

        request = self._build_request(
            messages=messages,
            tools=tools,
            max_completion_tokens=max_completion_tokens,
        )

        response = (
            self.client.chat.completions.create(
                **request
            )
        )

        return self._normalize_response(response)