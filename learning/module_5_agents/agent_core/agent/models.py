from typing import Literal
from pydantic import BaseModel


class AgentResult(BaseModel):

    agent_name: str
    run_id: str

    status: Literal[
        "completed",
        "incomplete",
        "limit_reached",
        "failed"
    ]

    estimated_cost_usd: float = 0.0

    cost_complete: bool = True

    finish_reason: str | None = None

    content: str | None = None

    tool_rounds: int = 0
    tool_calls: int = 0
    llm_calls: int = 0

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    usage_complete: bool = True

    duration_ms: float = 0

    error: str | None = None