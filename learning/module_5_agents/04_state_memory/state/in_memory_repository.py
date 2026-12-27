from threading import RLock

from ..conversations.repository import (
    ConversationRepository
)

from .repository import TravelStateRepository

from .models import (
    TravelState,
    ThreadTravelState
)

from .exceptions import (
    StateNotFoundError,
    StateVersionConflictError
)

class InMemoryTravelStateRepository(
    TravelStateRepository
):

    def __init__(
        self,
        conversation_repository: ConversationRepository
    ):

        self._conversation_repository = (
            conversation_repository
        )

        self._states: dict[
            tuple[str, str],
            ThreadTravelState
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

    def get_or_create(
        self,
        user_id: str,
        thread_id: str
    ) -> ThreadTravelState:

        self._verify_thread(
            user_id,
            thread_id
        )

        key = (user_id, thread_id)

        with self._lock:

            if key not in self._states:

                self._states[key] = ThreadTravelState(
                    user_id=user_id,
                    thread_id=thread_id
                )

            return self._states[key].model_copy(
                deep=True
            )


    def get(
        self,
        user_id: str,
        thread_id: str
    ) -> ThreadTravelState:

        self._verify_thread(
            user_id,
            thread_id
        )

        key = (user_id, thread_id)

        with self._lock:

            record = self._states.get(key)

            if record is None:

                raise StateNotFoundError(
                    "Thread state does not exist."
                )

            return record.model_copy(deep=True)

    def save(
        self,
        user_id: str,
        thread_id: str,
        state: TravelState,
        expected_version: int
    ) -> ThreadTravelState:

        self._verify_thread(
            user_id,
            thread_id
        )

        key = (user_id, thread_id)

        with self._lock:

            current = self._states.get(key)

            if current is None:

                raise StateNotFoundError(
                    "Thread state does not exist."
                )

            if current.version != expected_version:

                raise StateVersionConflictError(
                    f"Expected version {expected_version}, "
                    f"found version {current.version}."
                )

            if current.state == state:

                return current.model_copy(
                    deep=True
                )

            updated = ThreadTravelState(
                user_id=user_id,
                thread_id=thread_id,
                state=state,
                version=current.version + 1
            )

            self._states[key] = updated

            return updated.model_copy(deep=True)

    def reset(
        self,
        user_id: str,
        thread_id: str,
        expected_version: int
    ) -> ThreadTravelState:

        return self.save(
            user_id=user_id,
            thread_id=thread_id,
            state=TravelState(),
            expected_version=expected_version
        )