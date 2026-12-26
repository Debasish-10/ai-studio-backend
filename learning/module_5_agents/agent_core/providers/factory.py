import os

from collections.abc import Callable

from groq import Groq

from openai import OpenAI

from .base import LLMProvider

from .config import ProviderConfig

from .groq_provider import GroqProvider

from .gemini_provider import GeminiProvider


def _require_env(name: str) -> str:

    value = os.getenv(name)

    if not value or not value.strip():

        raise ValueError(
            f"Missing required environment variable: {name}"
        )

    return value.strip()


def build_groq_provider(
    config: ProviderConfig,
) -> LLMProvider:

    client = Groq(
        api_key=_require_env("GROQ_API_KEY"),
        timeout=config.timeout_seconds,
        max_retries=config.max_retries,
    )

    return GroqProvider(
        client=client,
        model=config.model,
    )


def build_gemini_provider(
    config: ProviderConfig,
) -> LLMProvider:

    client = OpenAI(
        api_key=_require_env("GEMINI_API_KEY"),

        base_url=(
            "https://generativelanguage.googleapis.com/"
            "v1beta/openai/"
        ),

        timeout=config.timeout_seconds,

        max_retries=config.max_retries,
    )

    return GeminiProvider(
        client=client,
        model=config.model,
    )


def create_provider(
    provider_name: str | None = None,
    *,
    model: str | None = None,
) -> LLMProvider:

    name = (
        provider_name
        if provider_name is not None
        else os.getenv("LLM_PROVIDER", "gemini")
    )

    name = name.strip().lower()

    builder = PROVIDER_BUILDERS.get(name)

    if builder is None:

        supported = ", ".join(
            sorted(PROVIDER_BUILDERS)
        )

        raise ValueError(
            f"Unsupported provider '{name}'. "
            f"Supported providers: {supported}"
        )

    config = ProviderConfig.from_env(
        provider_name=name,
        model=model,
    )

    return builder(config)


ProviderBuilder = Callable[
    [ProviderConfig],
    LLMProvider,
]

PROVIDER_BUILDERS: dict[str, ProviderBuilder] = {
    "groq": build_groq_provider,
    "gemini": build_gemini_provider,
}