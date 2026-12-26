from dataclasses import dataclass

from .base import LLMProvider


@dataclass(frozen=True)
class AgentProviders:

    planner: LLMProvider

    replanner: LLMProvider

    generator: LLMProvider

    evaluator: LLMProvider

    optimizer: LLMProvider

    @classmethod
    def single(
        cls,
        provider: LLMProvider,
    ) -> "AgentProviders":

        return cls(
            planner=provider,
            replanner=provider,
            generator=provider,
            evaluator=provider,
            optimizer=provider,
        )