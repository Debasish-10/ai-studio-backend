from .conversation_memory import ConversationMemory

from .models import ExtractionContext

from ..state.models import TravelState


class ExtractionContextBuilder:

    def __init__(
        self,
        memory: ConversationMemory,
        max_history_turns: int = 3
    ):

        if max_history_turns < 0:

            raise ValueError(
                "max_history_turns cannot be negative."
            )

        self.memory = memory

        self.max_history_turns = max_history_turns

    def build(
        self,
        user_id: str,
        thread_id: str,
        current_state: TravelState,
        user_query: str
    ) -> ExtractionContext:

        user_query = user_query.strip()

        if not user_query:

            raise ValueError(
                "User query cannot be empty."
            )

        turns = []

        if self.max_history_turns > 0:

            turns = self.memory.get_recent_turns(
                user_id=user_id,
                thread_id=thread_id,
                limit=self.max_history_turns
            )

        history = []

        for turn in turns:

            history.extend(
                turn.to_llm_messages()
            )

        return ExtractionContext(
            current_state=current_state,
            user_query=user_query,
            conversation_history=history,
            history_turns=len(turns)
        )