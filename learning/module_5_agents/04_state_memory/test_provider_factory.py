from dotenv import load_dotenv

from agent_core.providers.factory import (
    create_provider,
)

from agent_core.providers.base import LLMProvider

from unittest.mock import patch

import os

from agent_core.providers.config import ProviderConfig


load_dotenv()


def run_experiment(
    provider: LLMProvider,
):

    response = provider.invoke(
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an AI engineering tutor."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Explain persistent agent memory "
                    "in two short sentences."
                ),
            },
        ],
        tools=[],
        max_completion_tokens=1024,
    )

    print("\n========== PROVIDER ==========")

    print("Provider:", type(provider).__name__)

    print("Content:", response.content)

    print("Finish reason:", response.finish_reason)

    print("Usage:", response.usage)

    return response

if __name__ == "__main__":
    with patch.dict(
    os.environ,
    {"LLM_TIMEOUT_SECONDS": "-10"},
):

        try:

            config = ProviderConfig.from_env(
                provider_name="gemini"
            )

        except ValueError as exc:

            print(exc)