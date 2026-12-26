from dataclasses import dataclass
from threading import Lock
from time import perf_counter

from .base import LLMProvider

from .models import LLMResponse


@dataclass
class ProviderUsage:

    calls: int = 0

    successful_calls: int = 0

    failed_calls: int = 0

    prompt_tokens: int = 0

    completion_tokens: int = 0

    total_tokens: int = 0

    duration_ms: float = 0

    usage_complete: bool = True


class TrackedProvider(LLMProvider):

    def __init__(
        self,
        provider: LLMProvider,
        name: str,
    ):

        self.provider = provider

        self.name = name

        self.usage = ProviderUsage()

        self._lock = Lock()

    def invoke(
        self,
        messages: list[dict],
        tools: list[dict],
        max_completion_tokens: int | None = None,
    ) -> LLMResponse:

        started = perf_counter()

        with self._lock:

            self.usage.calls += 1

        try:

            response = self.provider.invoke(
                messages=messages,
                tools=tools,
                max_completion_tokens=max_completion_tokens,
            )

            with self._lock:

                self.usage.successful_calls += 1

                if response.usage is None:

                    self.usage.usage_complete = False

                else:

                    self.usage.prompt_tokens += (
                        response.usage.prompt_tokens
                    )

                    self.usage.completion_tokens += (
                        response.usage.completion_tokens
                    )

                    self.usage.total_tokens += (
                        response.usage.total_tokens
                    )

            return response

        except Exception:

            with self._lock:

                self.usage.failed_calls += 1

                self.usage.usage_complete = False

            raise

        finally:

            elapsed = (
                perf_counter() - started
            ) * 1000

            with self._lock:

                self.usage.duration_ms += elapsed