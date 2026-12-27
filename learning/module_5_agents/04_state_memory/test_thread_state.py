from dotenv import load_dotenv

from agent_core.providers.factory import create_provider

from .conversations.in_memory_repository import (
    InMemoryConversationRepository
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

from .state.requirements import (
    TravelRequirementChecker
)

from .state.thread_state_service import (
    ThreadStateService
)

from .state.models import TravelStateUpdate

from .state.exceptions import (
    StateVersionConflictError
)

from .conversations.exceptions import (
    ThreadNotFoundError
)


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

manager = TravelStateManager()

extractor = TravelStateExtractor(provider)

checker = TravelRequirementChecker()

service = ThreadStateService(
    repository=state_repository,
    extractor=extractor,
    manager=manager,
    checker=checker
)

USER_1 = "user_1"

USER_2 = "user_2"


thread_1 = conversation_repository.create_thread(
    user_id=USER_1,
    title="Bengaluru Trip"
)

thread_2 = conversation_repository.create_thread(
    user_id=USER_1,
    title="Goa Trip"
)

thread_3 = conversation_repository.create_thread(
    user_id=USER_2,
    title="Delhi Trip"
)

def process(
    user_id: str,
    thread_id: str,
    query: str
):

    print("\n" + "=" * 60)

    print("User:", user_id)
    print("Thread:", thread_id)
    print("Query:", query)

    result = service.process_message(
        user_id=user_id,
        thread_id=thread_id,
        user_query=query
    )

    print(
        result.model_dump_json(indent=2)
    )

    return result


def display_state(
    user_id: str,
    thread_id: str
):

    record = service.get_state(
        user_id=user_id,
        thread_id=thread_id
    )

    print(
        record.model_dump_json(indent=2)
    )

    return record


def main():
    print("\nEXPERIMENT 2")

    result = process(
        USER_1,
        thread_1.thread_id,
        "Plan a three-day trip from Kolkata "
        "to Bengaluru with a budget of 15000."
    )

    # print("\nEXPERIMENT 3")

    # process(
    #     USER_1,
    #     thread_2.thread_id,
    #     "Plan a five-day Goa trip "
    #     "with a budget of 30000."
    # )

    print("\nEXPERIMENT 4")

    result = process(
        USER_1,
        thread_1.thread_id,
        "Increase my budget by 5000."
    )

    assert result.record.state.budget == 20000

    assert result.record.version == 2

    # other = display_state(
    #     USER_1,
    #     thread_2.thread_id
    # )

    # assert other.state.budget == 30000

    # assert other.version == 1

    # print("\nEXPERIMENT 5")

    # process(
    #         USER_2,
    #         thread_3.thread_id,
    #         "Plan a Delhi trip with a budget of 10000."
    #     )

    # print("\nEXPERIMENT 6")

    # try:

    #     display_state(
    #         USER_2,
    #         thread_1.thread_id
    #     )

    # except ThreadNotFoundError as exc:

    #     print("Access blocked:", exc)

    # else:

    #     raise AssertionError(
    #         "Unauthorized access was allowed."
    #     )

    # print("\nEXPERIMENT 8")

    # result = process(
    #     USER_1,
    #     thread_1.thread_id,
    #     "Increase my budget."
    # )

    # assert result.action == "clarify"

    # assert result.record.state.budget == 20000

    # assert result.record.version == 2

    # print("\nEXPERIMENT 9")

    # another_service = ThreadStateService(
    #     repository=state_repository,
    #     extractor=extractor,
    #     manager=TravelStateManager(),
    #     checker=TravelRequirementChecker()
    # )

    # record = another_service.get_state(
    #     USER_1,
    #     thread_1.thread_id
    # )

    # print(record.model_dump_json(indent=2))

    # assert record.state.budget == 20000

    # assert record.version == 2

    # print("\nEXPERIMENT 10")

    # request_a = state_repository.get(
    #     USER_1,
    #     thread_1.thread_id
    # )

    # request_b = state_repository.get(
    #     USER_1,
    #     thread_1.thread_id
    # )

    # print("Request A version:", request_a.version)

    # print("Request B version:", request_b.version)

    # state_a = manager.apply_update(
    #     request_a.state,
    #     TravelStateUpdate(
    #         budget=25000
    #     )
    # )

    # state_b = manager.apply_update(
    #     request_b.state,
    #     TravelStateUpdate(
    #         destination="Mumbai"
    #     )
    # )

    # saved_a = state_repository.save(
    #     user_id=USER_1,
    #     thread_id=thread_1.thread_id,
    #     state=state_a,
    #     expected_version=request_a.version
    # )

    # print("Request A saved:", saved_a.version)

    # try:

    #     state_repository.save(
    #         user_id=USER_1,
    #         thread_id=thread_1.thread_id,
    #         state=state_b,
    #         expected_version=request_b.version
    #     )

    # except StateVersionConflictError as exc:

    #     print("Conflict detected:", exc)

    # else:

    #     raise AssertionError(
    #         "Stale write was accepted."
    #     )

    # final_record = display_state(
    #     USER_1,
    #     thread_1.thread_id
    # )

    # assert final_record.state.budget == 25000

    # assert final_record.state.destination == (
    #     request_a.state.destination
    # )

    print("\nEXPERIMENT 11")

    reset_record = service.reset_state(
        USER_1,
        thread_1.thread_id
    )

    print(
        reset_record.model_dump_json(indent=2)
    )

    assert reset_record.state.budget is None

    assert reset_record.state.destination is None

    assert reset_record.version == 4

    other_record = display_state(
        USER_1,
        thread_2.thread_id
    )

    assert other_record.state.budget == 30000


if __name__ == "__main__":
    main()