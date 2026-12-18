from abc import ABC, abstractmethod

from providers.models import LLMResponse


class LLMProvider(ABC):

    @abstractmethod
    def invoke(
        self,
        messages: list[dict],
        tools: list[dict],
        max_completion_tokens: int | None = None
    ) -> LLMResponse:
        pass