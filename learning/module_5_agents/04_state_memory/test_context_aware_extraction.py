import json

from dotenv import load_dotenv

from agent_core.providers.factory import create_provider

from .conversations.in_memory_repository import (
    InMemoryConversationRepository
)

from .memory.conversation_memory import (
    ConversationMemory
)

from .state.models import TravelState

from .state.travel_state_extractor import (
    TravelStateExtractor
)

from .state.travel_state_manager import (
    TravelStateManager
)


load_dotenv()


provider = create_provider()

extractor = TravelStateExtractor(provider)

manager = TravelStateManager()

repository = InMemoryConversationRepository()

memory = ConversationMemory(repository)


USER_ID = "user_1"

INITIAL_STATE = TravelState(
    origin="Kolkata",
    destination="Bengaluru",
    budget=15000,
    duration_days=3,
    travellers=2,
    hotel_preference="standard"
)

def create_history(
    turns: list[tuple[str, str]]
) -> list[dict]:

    thread = repository.create_thread(
        user_id=USER_ID,
        title="Context Extraction Test"
    )

    for user_message, assistant_message in turns:

        run = repository.start_run(
            user_id=USER_ID,
            thread_id=thread.thread_id,
            agent_name="Travel Agent",
            user_query=user_message
        )

        repository.complete_run(
            user_id=USER_ID,
            run_id=run.run_id,
            assistant_response=assistant_message
        )

    return memory.get_llm_messages(
        user_id=USER_ID,
        thread_id=thread.thread_id
    )

def run_experiment(
    title: str,
    user_query: str,
    history: list[dict] | None = None,
    state: TravelState = INITIAL_STATE
):

    print("\n" + "=" * 70)

    print(title)

    print("=" * 70)

    print("\nCURRENT STATE")

    print(
        state.model_dump_json(indent=2)
    )

    print("\nCONVERSATION HISTORY")

    print(
        json.dumps(
            history or [],
            indent=2,
            ensure_ascii=False
        )
    )

    print("\nLATEST USER MESSAGE")

    print(user_query)

    extraction = extractor.extract(
        current_state=state,
        user_query=user_query,
        conversation_history=history
    )

    print("\nEXTRACTION RESULT")

    print(
        extraction.model_dump_json(
            indent=2,
            exclude_unset=True
        )
    )

    if extraction.action != "update":

        print("\nState preserved.")

        if extraction.clarification:

            print(
                "Clarification:",
                extraction.clarification
            )

        return extraction, state

    update = extractor.resolve_update(
        current_state=state,
        extraction=extraction
    )

    updated_state = manager.apply_update(
        current_state=state,
        update=update
    )

    changes = manager.get_changes(
        state,
        updated_state
    )

    print("\nRESOLVED UPDATE")

    print(
        update.model_dump_json(
            indent=2,
            exclude_unset=True
        )
    )

    print("\nCHANGES")

    print(
        json.dumps(
            changes,
            indent=2,
            ensure_ascii=False
        )
    )

    print("\nFINAL STATE")

    print(
        updated_state.model_dump_json(indent=2)
    )

    return extraction, updated_state

def main():
    history = create_history([
        (
            "I am considering Goa, Mumbai and Pune.",
            "Which of these destinations do you prefer?"
        ),
        (
            "Give me a moment to decide.",
            "Sure, take your time."
        )
    ])

    run_experiment(
        title="EXPERIMENT 13B - Truncated history",
        user_query="Let's go with the second one.",
        history=history[-2:]
    )
if __name__ == "__main__":
    main()