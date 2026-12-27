from copy import deepcopy


class InMemoryConversationStore:

    def __init__(self):

        self._conversations: dict[
            tuple[str, str],
            list[dict]
        ] = {}

    def get_messages(
        self,
        user_id: str,
        thread_id: str,
    ) -> list[dict]:

        key = (user_id, thread_id)

        messages = self._conversations.get(
            key,
            [],
        )

        return deepcopy(messages)

    def append_turn(
        self,
        user_id: str,
        thread_id: str,
        user_message: str,
        assistant_message: str,
    ) -> None:

        key = (user_id, thread_id)

        if key not in self._conversations:

            self._conversations[key] = []

        self._conversations[key].extend([
            {
                "role": "user",
                "content": user_message,
            },
            {
                "role": "assistant",
                "content": assistant_message,
            },
        ])

    def clear(
        self,
        user_id: str,
        thread_id: str,
    ) -> None:

        key = (user_id, thread_id)

        self._conversations.pop(
            key,
            None,
        )

    def message_count(
        self,
        user_id: str,
        thread_id: str,
    ) -> int:

        key = (user_id, thread_id)

        return len(
            self._conversations.get(key, [])
        )