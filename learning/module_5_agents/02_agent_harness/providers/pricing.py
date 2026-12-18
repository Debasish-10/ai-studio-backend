from dataclasses import dataclass

from providers.models import TokenUsage


@dataclass(frozen=True)
class ModelPricing:

    input_per_million: float
    output_per_million: float

    def calculate(self, usage: TokenUsage) -> float:

        input_cost = (
            usage.prompt_tokens
            / 1_000_000
            * self.input_per_million
        )

        output_cost = (
            usage.completion_tokens
            / 1_000_000
            * self.output_per_million
        )

        return input_cost + output_cost