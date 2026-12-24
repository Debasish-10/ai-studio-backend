import asyncio

from collections.abc import Callable
from typing import TypeVar

from .exceptions import (
    PlanGenerationError,
    GenerationRetriesExhausted,
)


T = TypeVar("T")


class GenerationRetrier:

    def __init__(
        self,
        max_retries: int = 1,
    ):

        if max_retries < 0:
            raise ValueError(
                "max_retries cannot be negative."
            )

        self.max_retries = max_retries

        self.total_retries = 0

        self.failures: list[dict] = []

    async def run(
        self,
        operation: str,
        function: Callable[..., T],
        **kwargs,
    ) -> T:

        for attempt in range(self.max_retries + 1):

            try:

                return await asyncio.to_thread(
                    function,
                    **kwargs,
                )

            except PlanGenerationError as exc:

                self.failures.append({
                    "operation": operation,
                    "attempt": attempt + 1,
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                })

                if attempt >= self.max_retries:

                    raise GenerationRetriesExhausted(
                        f"{operation} failed after "
                        f"{attempt + 1} attempts."
                    ) from exc

                self.total_retries += 1

                print(
                    f"[RETRY] {operation} | "
                    f"retry {attempt + 1}/"
                    f"{self.max_retries} | "
                    f"{type(exc).__name__}"
                )

        raise RuntimeError(
            "Unexpected retry-loop termination."
        )