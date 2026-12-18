from pydantic import BaseModel, Field

class AgentConfig(BaseModel):

    name: str
    system_prompt: str

    allowed_tools: frozenset[str] = Field(
        default_factory=frozenset
    )

    max_tool_rounds: int = Field(default=4, ge=0)

    max_tool_calls: int = Field(default=10, ge=0)

    max_completion_tokens: int = Field(
        default=2048,
        gt=0
    )

    max_total_tokens: int = Field(
        default=10000,
        gt=0
    )

    max_cost_usd: float | None = Field(
        default=None,
        gt=0
    )