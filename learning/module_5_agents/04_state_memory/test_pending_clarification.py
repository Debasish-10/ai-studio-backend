import json

from .conversations.in_memory_repository import (
    InMemoryConversationRepository
)

from .conversations.exceptions import (
    ThreadNotFoundError
)

from .memory.conversation_memory import (
    ConversationMemory
)

from datetime import datetime, timezone, timedelta

from unittest.mock import patch

from .test_integrated_state import (
    provider,
    conversation_repository,
    state_repository,
    service as state_service,
    create_test_thread,
    add_turn,
    USER_1,
    USER_2
)

from .state.models import (
    TravelState,
    TravelStateUpdate,
    PendingClarification
)

from .clarification.repository import (
    InMemoryClarificationRepository
)

from .clarification.resolver import (
    ClarificationResolver
)

from .clarification.service import (
    ClarificationService
)

from .conversations.exceptions import (
    ThreadNotFoundError
)

clarification_repository = (
    InMemoryClarificationRepository(
        conversation_repository=conversation_repository
    )
)

resolver = ClarificationResolver()

clarification_service = ClarificationService(
    state_service=state_service,
    repository=clarification_repository,
    resolver=resolver,
    max_attempts=3
)

repository = InMemoryConversationRepository()

memory = ConversationMemory(
    repository=repository
)


USER_1 = "user_1"

USER_2 = "user_2"


thread_1 = repository.create_thread(
    user_id=USER_1,
    title="Bengaluru Trip"
)

thread_2 = repository.create_thread(
    user_id=USER_1,
    title="Goa Trip"
)

def add_turn(
    user_id: str,
    thread_id: str,
    user_message: str,
    assistant_message: str
):

    run = repository.start_run(
        user_id=user_id,
        thread_id=thread_id,
        agent_name="Travel Agent",
        user_query=user_message
    )

    repository.complete_run(
        user_id=user_id,
        run_id=run.run_id,
        assistant_response=assistant_message
    )

    return run.run_id


def display_memory(
    user_id: str,
    thread_id: str
):

    messages = memory.get_llm_messages(
        user_id=user_id,
        thread_id=thread_id
    )

    print(
        json.dumps(
            messages,
            indent=2,
            ensure_ascii=False
        )
    )

    print("Messages:", len(messages))

    print(
        "Completed turns:",
        memory.count_turns(
            user_id,
            thread_id
        )
    )

    return messages

def new_thread():

    return create_test_thread(
        title="Clarification Test",
        state=TravelState(
            origin="Kolkata",
            destination="Bengaluru",
            budget=15000,
            duration_days=3,
            travellers=2
        )
    )

def process(
    thread_id: str,
    query: str,
    user_id: str = USER_1
):

    print("\n" + "=" * 60)

    print("USER:", query)

    result = clarification_service.process_message(
        user_id=user_id,
        thread_id=thread_id,
        user_query=query
    )

    print(
        result.model_dump_json(indent=2)
    )

    return result


def main():
    print("\nEXPERIMENT 13")

    thread_a = new_thread()

    thread_b = new_thread()

    process(
        thread_a.thread_id,
        "Increase my budget."
    )

    process(
        thread_b.thread_id,
        "Reduce my budget."
    )

    result_a = process(
        thread_a.thread_id,
        "5000"
    )

    result_b = process(
        thread_b.thread_id,
        "5000"
    )

    assert result_a.record.state.budget == 20000

    assert result_b.record.state.budget == 10000

if __name__ == "__main__":
    main()
