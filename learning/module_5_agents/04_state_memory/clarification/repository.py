from threading import RLock

from ..conversations.repository import (
    ConversationRepository
)

from ..state.models import PendingClarification

class InMemoryClarificationRepository:

    def __init__(
        self,
        conversation_repository: ConversationRepository
    ):

        self._conversation_repository = (
            conversation_repository
        )

        self._pending: dict[
            tuple[str, str],
            PendingClarification
        ] = {}

        self._lock = RLock()

    def _verify_thread(
        self,
        user_id: str,
        thread_id: str
    ) -> None:

        self._conversation_repository.get_thread(
            user_id=user_id,
            thread_id=thread_id
        )

    def save(
        self,
        pending: PendingClarification
    ) -> None:

        self._verify_thread(
            pending.user_id,
            pending.thread_id
        )

        key = (
            pending.user_id,
            pending.thread_id
        )

        with self._lock:

            self._pending[key] = pending.model_copy(
                deep=True
            )

    def get(
        self,
        user_id: str,
        thread_id: str
    ) -> PendingClarification | None:

        self._verify_thread(
            user_id,
            thread_id
        )

        key = (user_id, thread_id)

        with self._lock:

            pending = self._pending.get(key)

            if pending is None:
                return None

            return pending.model_copy(deep=True)

    def clear(
        self,
        user_id: str,
        thread_id: str
    ) -> None:

        self._verify_thread(
            user_id,
            thread_id
        )

        key = (user_id, thread_id)

        with self._lock:

            self._pending.pop(key, None)