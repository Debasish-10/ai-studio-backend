from datetime import datetime, timezone
from enum import Enum
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


def generate_id() -> str:

    return str(uuid4())


def utc_now() -> datetime:

    return datetime.now(timezone.utc)


class MessageRole(str, Enum):

    SYSTEM = "system"

    USER = "user"

    ASSISTANT = "assistant"

    TOOL = "tool"


class RunStatus(str, Enum):

    PENDING = "pending"

    RUNNING = "running"

    COMPLETED = "completed"

    FAILED = "failed"

    CANCELLED = "cancelled"


class ConversationThread(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )

    thread_id: str = Field(
        default_factory=generate_id
    )

    user_id: str = Field(
        min_length=1
    )

    title: str = Field(
        min_length=1,
        max_length=200,
    )

    created_at: datetime = Field(
        default_factory=utc_now
    )

    updated_at: datetime = Field(
        default_factory=utc_now
    )


class AgentRun(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )

    run_id: str = Field(
        default_factory=generate_id
    )

    thread_id: str

    user_id: str

    agent_name: str

    status: RunStatus = RunStatus.PENDING

    llm_calls: int = Field(
        default=0,
        ge=0,
    )

    tool_calls: int = Field(
        default=0,
        ge=0,
    )

    total_tokens: int = Field(
        default=0,
        ge=0,
    )

    estimated_cost_usd: float | None = Field(
        default=None,
        ge=0,
    )

    created_at: datetime = Field(
        default_factory=utc_now
    )

    started_at: datetime | None = None

    completed_at: datetime | None = None

    error: str | None = None


class ConversationMessage(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    message_id: str = Field(
        default_factory=generate_id
    )

    thread_id: str

    run_id: str

    role: MessageRole

    content: str = Field(
        min_length=1
    )

    sequence_number: int = Field(
        ge=1
    )

    created_at: datetime = Field(
        default_factory=utc_now
    )

    def to_llm_message(self) -> dict:

        return {
            "role": self.role.value,
            "content": self.content,
        }