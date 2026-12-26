import os

from pydantic import BaseModel, ConfigDict, Field


class ProviderConfig(BaseModel):

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    name: str = Field(min_length=1)

    model: str = Field(min_length=1)

    timeout_seconds: float = Field(
        default=30.0,
        gt=0,
    )

    max_retries: int = Field(
        default=0,
        ge=0,
    )

    @classmethod
    def from_env(
        cls,
        provider_name: str | None = None,
        model: str | None = None,
    ) -> "ProviderConfig":

        name = (
            provider_name
            if provider_name is not None
            else os.getenv("LLM_PROVIDER", "gemini")
        )

        name = name.strip().lower()

        model_name = (
            model
            if model is not None
            else os.getenv(
                f"{name.upper()}_MODEL",
                "",
            )
        )

        if not model_name.strip():

            raise ValueError(
                f"Missing model configuration for {name}."
            )

        return cls(
            name=name,
            model=model_name.strip(),

            timeout_seconds=os.getenv(
                "LLM_TIMEOUT_SECONDS",
                "30",
            ),

            max_retries=os.getenv(
                "LLM_MAX_RETRIES",
                "0",
            ),
        )