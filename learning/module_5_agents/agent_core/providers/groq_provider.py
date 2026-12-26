from groq import Groq

from .openai_compatible import (
    OpenAICompatibleProvider,
)


class GroqProvider(OpenAICompatibleProvider):

    def __init__(
        self,
        client: Groq,
        model: str,
    ):

        super().__init__(
            client=client,
            model=model,
        )

    def _completion_parameter(self) -> str:

        return "max_completion_tokens"