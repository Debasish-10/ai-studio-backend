from uuid import uuid4
from time import perf_counter

from pydantic import BaseModel, Field
from ..providers.models import TokenUsage
from ..providers.pricing import ModelPricing


class ExecutionContext(BaseModel):

    run_id: str = Field(
        default_factory=lambda: str(uuid4())
    )

    user_id: str | None = None
    thread_id: str | None = None

    messages: list[dict] = Field(
        default_factory=list
    )

    tool_rounds: int = 0
    tool_calls: int = 0
    llm_calls: int = 0

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    usage_complete: bool = True

    estimated_cost_usd: float = 0.0

    cost_complete: bool = True

    start_time: float = Field(
        default_factory=perf_counter
    )

    def add_message(self, message: dict) -> None:
        self.messages.append(message)

    def record_llm_call(
        self,
        usage: TokenUsage | None,
        pricing: ModelPricing | None = None
    ) -> None:

        self.llm_calls += 1

        if usage is None:
            self.usage_complete = False
            self.cost_complete = False
            return

        self.prompt_tokens += usage.prompt_tokens
        self.completion_tokens += usage.completion_tokens
        self.total_tokens += usage.total_tokens

        if pricing is not None:
            self.estimated_cost_usd += pricing.calculate(usage)
        else:
            self.cost_complete = False

    def record_tool_call(self) -> None:
        self.tool_calls += 1

    def record_tool_round(self) -> None:
        self.tool_rounds += 1

    def get_duration_ms(self) -> float:
        return round(
            (perf_counter() - self.start_time) * 1000,
            2
        )