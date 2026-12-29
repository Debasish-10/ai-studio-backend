from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator
)

from ..conversations.models import (
    ConversationMessage,
    MessageRole
)

from ..state.models import TravelState


class ConversationTurn(BaseModel):

    model_config = ConfigDict(
        frozen=True,
        extra="forbid"
    )

    run_id: str

    thread_id: str

    user_message: ConversationMessage

    assistant_message: ConversationMessage

    @model_validator(mode="after")
    def validate_turn(self):

        if self.user_message.role != MessageRole.USER:

            raise ValueError(
                "Expected a user message."
            )

        if (
            self.assistant_message.role
            != MessageRole.ASSISTANT
        ):

            raise ValueError(
                "Expected an assistant message."
            )

        for message in (
            self.user_message,
            self.assistant_message
        ):

            if message.run_id != self.run_id:

                raise ValueError(
                    "Run ID mismatch."
                )

            if message.thread_id != self.thread_id:

                raise ValueError(
                    "Thread ID mismatch."
                )

        if (
            self.user_message.sequence_number
            >= self.assistant_message.sequence_number
        ):

            raise ValueError(
                "Invalid message ordering."
            )

        return self

    def to_llm_messages(self) -> list[dict]:

        return [
            self.user_message.to_llm_message(),
            self.assistant_message.to_llm_message()
        ]

class ExtractionContext(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True
    )

    current_state: TravelState

    user_query: str = Field(
        min_length=1
    )

    conversation_history: list[dict] = Field(
        default_factory=list
    )

    history_turns: int = Field(
        default=0,
        ge=0
    )