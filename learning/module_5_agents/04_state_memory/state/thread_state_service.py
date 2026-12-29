from .models import (
    ThreadStateResult,
    ThreadTravelState
)

from .repository import TravelStateRepository

from .travel_state_extractor import (
    TravelStateExtractor
)

from .travel_state_manager import (
    TravelStateManager
)

from .requirements import (
    TravelRequirementChecker
)

from ..memory.extraction_context_builder import (
    ExtractionContextBuilder
)


class ThreadStateService:

    def __init__(
        self,
        repository: TravelStateRepository,
        extractor: TravelStateExtractor,
        manager: TravelStateManager,
        checker: TravelRequirementChecker,
        context_builder: ExtractionContextBuilder | None = None
    ):

        self.repository = repository

        self.extractor = extractor

        self.manager = manager

        self.checker = checker

        self.context_builder = context_builder

    def process_message(
        self,
        user_id: str,
        thread_id: str,
        user_query: str
    ) -> ThreadStateResult:

        # 1. Retrieve the current structured state

        record = self.repository.get_or_create(
            user_id=user_id,
            thread_id=thread_id
        )

        # 2. Retrieve and prepare conversation context

        history = []

        if self.context_builder is not None:

            context = self.context_builder.build(
                user_id=user_id,
                thread_id=thread_id,
                current_state=record.state,
                user_query=user_query
            )

            history = context.conversation_history

            user_query = context.user_query

            print(
                "Selected history turns:",
                context.history_turns
            )

            print(
                "Selected history messages:",
                len(history)
            )

        # 3. Perform context-aware extraction

        extraction = self.extractor.extract(
            current_state=record.state,
            user_query=user_query,
            conversation_history=history
        )

        # 4. Handle clarification or unrelated messages

        if extraction.action != "update":

            return ThreadStateResult(
                action=extraction.action,
                record=record,
                missing_fields=self.checker.get_missing_fields(
                    record.state
                ),
                ready_for_planning=self.checker.is_ready(
                    record.state
                ),
                clarification=extraction.clarification
            )

        # 5. Resolve absolute and relative updates

        update = self.extractor.resolve_update(
            current_state=record.state,
            extraction=extraction
        )

        # 6. Apply and validate changes

        updated_state = self.manager.apply_update(
            current_state=record.state,
            update=update
        )

        # 7. Identify actual changes

        changes = self.manager.get_changes(
            record.state,
            updated_state
        )

        # 8. Save using optimistic concurrency control

        saved_record = self.repository.save(
            user_id=user_id,
            thread_id=thread_id,
            state=updated_state,
            expected_version=record.version
        )

        # 9. Return structured result

        return ThreadStateResult(
            action="update",
            record=saved_record,
            changes=changes,
            missing_fields=self.checker.get_missing_fields(
                saved_record.state
            ),
            ready_for_planning=self.checker.is_ready(
                saved_record.state
            ),
            clarification=self.checker.build_clarification(
                saved_record.state
            )
        )

    def get_state(
        self,
        user_id: str,
        thread_id: str
    ) -> ThreadTravelState:

        return self.repository.get_or_create(
            user_id=user_id,
            thread_id=thread_id
        )

    def reset_state(
        self,
        user_id: str,
        thread_id: str
    ) -> ThreadTravelState:

        record = self.repository.get_or_create(
            user_id=user_id,
            thread_id=thread_id
        )

        return self.repository.reset(
            user_id=user_id,
            thread_id=thread_id,
            expected_version=record.version
        )