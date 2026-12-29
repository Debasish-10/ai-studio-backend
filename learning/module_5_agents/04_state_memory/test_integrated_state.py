from dotenv import load_dotenv

from agent_core.providers.factory import (
    create_provider
)

from .conversations.in_memory_repository import (
    InMemoryConversationRepository
)

from .conversations.exceptions import (
    ThreadNotFoundError
)

from .memory.conversation_memory import (
    ConversationMemory
)

from .memory.extraction_context_builder import (
    ExtractionContextBuilder
)

from .state.in_memory_repository import (
    InMemoryTravelStateRepository
)

from .state.travel_state_manager import (
    TravelStateManager
)

from .state.travel_state_extractor import (
    TravelStateExtractor
)

from .state.thread_state_service import (
    ThreadStateService
)

from .state.requirements import (
    TravelRequirementChecker
)

from .state.models import TravelState


load_dotenv()

provider = create_provider()


conversation_repository = (
    InMemoryConversationRepository()
)


state_repository = (
    InMemoryTravelStateRepository(
        conversation_repository=conversation_repository
    )
)


memory = ConversationMemory(
    repository=conversation_repository
)


context_builder = ExtractionContextBuilder(
    memory=memory,
    max_history_turns=3
)


extractor = TravelStateExtractor(
    provider=provider
)


manager = TravelStateManager()


checker = TravelRequirementChecker()


service = ThreadStateService(
    repository=state_repository,
    extractor=extractor,
    manager=manager,
    checker=checker,
    context_builder=context_builder
)


USER_1 = "user_1"

USER_2 = "user_2"

def create_test_thread(
    title: str,
    state: TravelState,
    user_id: str = USER_1
):

    thread = conversation_repository.create_thread(
        user_id=user_id,
        title=title
    )

    record = state_repository.get_or_create(
        user_id=user_id,
        thread_id=thread.thread_id
    )

    state_repository.save(
        user_id=user_id,
        thread_id=thread.thread_id,
        state=state,
        expected_version=record.version
    )

    return thread

def add_turn(
    thread_id: str,
    user_message: str,
    assistant_message: str,
    user_id: str = USER_1
):

    run = conversation_repository.start_run(
        user_id=user_id,
        thread_id=thread_id,
        agent_name="Travel Agent",
        user_query=user_message
    )

    conversation_repository.complete_run(
        user_id=user_id,
        run_id=run.run_id,
        assistant_response=assistant_message
    )

def process(
    thread_id: str,
    user_query: str,
    selected_service: ThreadStateService = service,
    user_id: str = USER_1
):

    print("\n" + "=" * 60)

    print("Thread:", thread_id)

    print("User query:", user_query)

    result = selected_service.process_message(
        user_id=user_id,
        thread_id=thread_id,
        user_query=user_query
    )

    print("\nRESULT")

    print(
        result.model_dump_json(indent=2)
    )

    return result

def main():
    print("\nEXPERIMENT 5")

    limited_builder = ExtractionContextBuilder(
        memory=memory,
        max_history_turns=2
    )

    limited_service = ThreadStateService(
        repository=state_repository,
        extractor=extractor,
        manager=manager,
        checker=checker,
        context_builder=limited_builder
    )

    thread_5 = create_test_thread(
        title="Limited Context",
        state=TravelState(
            destination="Bengaluru",
            budget=15000
        )
    )

    add_turn(
        thread_5.thread_id,
        "I need accommodation.",
        "You can choose budget, standard or luxury hotels."
    )

    add_turn(
        thread_5.thread_id,
        "Let me think about it.",
        "Sure, take your time."
    )

    result = process(
        thread_id=thread_5.thread_id,
        user_query="Let's go with the second one.",
        selected_service=limited_service
    )

if __name__ == "__main__":
    main()