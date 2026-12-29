from collections import defaultdict

from ..conversations.repository import (
    ConversationRepository
)

from ..conversations.models import (
    ConversationMessage,
    MessageRole,
    RunStatus
)

from .models import ConversationTurn

class ConversationMemory:

    def __init__(
        self,
        repository: ConversationRepository
    ):

        self.repository = repository


    def get_completed_turns(
        self,
        user_id: str,
        thread_id: str
    ) -> list[ConversationTurn]:

        messages = self.repository.get_messages(
            user_id=user_id,
            thread_id=thread_id
        )

        messages_by_run: dict[
            str,
            list[ConversationMessage]
        ] = defaultdict(list)

        for message in messages:

            messages_by_run[
                message.run_id
            ].append(message)

        turns = []

        for run_id, run_messages in (
            messages_by_run.items()
        ):

            run = self.repository.get_run(
                user_id=user_id,
                run_id=run_id
            )

            if run.thread_id != thread_id:

                raise ValueError(
                    "Run belongs to another thread."
                )

            if run.status != RunStatus.COMPLETED:
                continue

            ordered_messages = sorted(
                run_messages,
                key=lambda message: (
                    message.sequence_number
                )
            )

            user_messages = [
                message
                for message in ordered_messages
                if message.role == MessageRole.USER
            ]

            assistant_messages = [
                message
                for message in ordered_messages
                if message.role == MessageRole.ASSISTANT
            ]

            if (
                len(user_messages) != 1
                or not assistant_messages
            ):
                continue

            turn = ConversationTurn(
                run_id=run_id,
                thread_id=thread_id,
                user_message=user_messages[0],
                assistant_message=assistant_messages[-1]
            )

            turns.append(turn)

        return sorted(
            turns,
            key=lambda turn: (
                turn.user_message.sequence_number
            )
        )

    def get_llm_messages(
        self,
        user_id: str,
        thread_id: str
    ) -> list[dict]:

        turns = self.get_completed_turns(
            user_id=user_id,
            thread_id=thread_id
        )

        messages = []

        for turn in turns:

            messages.extend(
                turn.to_llm_messages()
            )

        return messages


    def get_last_turn(
        self,
        user_id: str,
        thread_id: str
    ) -> ConversationTurn | None:

        turns = self.get_completed_turns(
            user_id=user_id,
            thread_id=thread_id
        )

        if not turns:
            return None

        return turns[-1]


    def get_recent_turns(
        self,
        user_id: str,
        thread_id: str,
        limit: int
    ) -> list[ConversationTurn]:

        if limit <= 0:

            raise ValueError(
                "Limit must be greater than zero."
            )

        turns = self.get_completed_turns(
            user_id=user_id,
            thread_id=thread_id
        )

        return turns[-limit:]


    def get_recent_llm_messages(
        self,
        user_id: str,
        thread_id: str,
        limit: int
    ) -> list[dict]:

        turns = self.get_recent_turns(
            user_id=user_id,
            thread_id=thread_id,
            limit=limit
        )

        messages = []

        for turn in turns:

            messages.extend(
                turn.to_llm_messages()
            )

        return messages


    def count_turns(
        self,
        user_id: str,
        thread_id: str
    ) -> int:

        return len(
            self.get_completed_turns(
                user_id=user_id,
                thread_id=thread_id
            )
        )