from ..state.models import (
    PendingClarification,
    ThreadTravelState,
    ClarificationResult
)

from ..state.thread_state_service import (
    ThreadStateService
)

from ..state.exceptions import (
    StateVersionConflictError
)

from .repository import (
    InMemoryClarificationRepository
)

from .resolver import ClarificationResolver

class ClarificationService:

    def __init__(
        self,
        state_service: ThreadStateService,
        repository: InMemoryClarificationRepository,
        resolver: ClarificationResolver,
        max_attempts: int = 3
    ):

        if max_attempts < 1:

            raise ValueError(
                "max_attempts must be positive."
            )

        self.state_service = state_service

        self.repository = repository

        self.resolver = resolver

        self.max_attempts = max_attempts

    def _result(
        self,
        record: ThreadTravelState,
        action: str,
        question: str | None = None,
        pending: PendingClarification | None = None,
        changes: dict | None = None
    ) -> ClarificationResult:

        return ClarificationResult(
            action=action,
            record=record,
            question=question,
            pending=pending,
            resolution="deterministic",
            changes=changes or {},
            ready_for_planning=(
                self.state_service.checker.is_ready(
                    record.state
                )
            )
        )

    def _handle_invalid_response(
        self,
        record: ThreadTravelState,
        pending: PendingClarification
    ) -> ClarificationResult:

        attempts = pending.attempts + 1

        if attempts >= self.max_attempts:

            self.repository.clear(
                record.user_id,
                record.thread_id
            )

            return self._result(
                record=record,
                action="cancelled",
                question=(
                    "Maximum clarification attempts reached. "
                    "Please restate your request."
                )
            )

        updated_pending = (
            PendingClarification.model_validate({
                **pending.model_dump(),
                "attempts": attempts
            })
        )

        self.repository.save(updated_pending)

        return self._result(
            record=record,
            action="clarify",
            pending=updated_pending,
            question=(
                "Please provide a valid positive value. "
                + pending.question
            )
        )

    def _llm_fallback(
        self,
        user_id: str,
        thread_id: str,
        user_query: str
    ) -> ClarificationResult:

        result = self.state_service.process_message(
            user_id=user_id,
            thread_id=thread_id,
            user_query=user_query
        )

        return ClarificationResult(
            action=result.action,
            record=result.record,
            question=result.clarification,
            resolution="llm",
            changes=result.changes,
            ready_for_planning=result.ready_for_planning
        )

    def process_message(
        self,
        user_id: str,
        thread_id: str,
        user_query: str
    ) -> ClarificationResult:

        user_query = user_query.strip()

        if not user_query:

            raise ValueError(
                "User query cannot be empty."
            )

        # 1. Load current structured state

        record = self.state_service.get_state(
            user_id=user_id,
            thread_id=thread_id
        )

        # 2. Retrieve pending clarification

        pending = self.repository.get(
            user_id=user_id,
            thread_id=thread_id
        )

        # 3. Handle cancellation

        if (
            pending is not None
            and self.resolver.is_cancellation(user_query)
        ):

            self.repository.clear(
                user_id,
                thread_id
            )

            return self._result(
                record=record,
                action="cancelled",
                question="Requested change cancelled."
            )

        # 4. Detect a new incomplete request

        new_pending = self.resolver.detect(
            record=record,
            user_query=user_query
        )

        if new_pending is not None:

            self.repository.save(new_pending)

            return self._result(
                record=record,
                action="clarify",
                question=new_pending.question,
                pending=new_pending
            )

        # 5. No pending clarification

        if pending is None:

            return self._llm_fallback(
                user_id,
                thread_id,
                user_query
            )

        # 6. Check expiry

        if pending.is_expired():

            self.repository.clear(
                user_id,
                thread_id
            )

            return self._result(
                record=record,
                action="expired",
                question=(
                    "Your previous request has expired. "
                    "Please restate the change."
                )
            )

        # 7. Check state version

        if pending.state_version != record.version:

            self.repository.clear(
                user_id,
                thread_id
            )

            return self._result(
                record=record,
                action="stale",
                question=(
                    "Your travel information has changed. "
                    "Please confirm the requested change again."
                )
            )

        # 8. Parse deterministic response

        value = self.resolver.parse_value(
            user_query=user_query,
            field=pending.field
        )

        # 9. Complex response or changed intent

        if value is None:

            result = self._llm_fallback(
                user_id,
                thread_id,
                user_query
            )

            self.repository.clear(
                user_id,
                thread_id
            )

            return result

        # 10. Resolve and validate the numerical update

        try:

            update = self.resolver.resolve(
                pending=pending,
                record=record,
                value=value
            )

            updated_state = (
                self.state_service.manager.apply_update(
                    current_state=record.state,
                    update=update
                )
            )

        except ValueError:

            return self._handle_invalid_response(
                record=record,
                pending=pending
            )

        # 11. Calculate actual changes

        changes = self.state_service.manager.get_changes(
            record.state,
            updated_state
        )

        # 12. Save with optimistic concurrency control

        try:

            saved = self.state_service.repository.save(
                user_id=user_id,
                thread_id=thread_id,
                state=updated_state,
                expected_version=record.version
            )

        except StateVersionConflictError:

            self.repository.clear(
                user_id,
                thread_id
            )

            latest = self.state_service.get_state(
                user_id,
                thread_id
            )

            return self._result(
                record=latest,
                action="stale",
                question=(
                    "State changed during processing. "
                    "Please confirm your request again."
                )
            )

        # 13. Remove the completed clarification

        self.repository.clear(
            user_id,
            thread_id
        )

        # 14. Return final result

        return self._result(
            record=saved,
            action="update",
            changes=changes,
            question=(
                self.state_service.checker.build_clarification(
                    saved.state
                )
            )
        )