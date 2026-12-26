from openai import OpenAI

from .openai_compatible import (
    OpenAICompatibleProvider,
)


class GeminiProvider(OpenAICompatibleProvider):

    def __init__(
        self,
        client: OpenAI,
        model: str,
    ):

        super().__init__(
            client=client,
            model=model,
        )

    def _completion_parameter(self) -> str:

        return "max_tokens"