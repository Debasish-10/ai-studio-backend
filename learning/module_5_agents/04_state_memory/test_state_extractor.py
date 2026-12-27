from dotenv import load_dotenv

from agent_core.providers.factory import create_provider

from .state.models import TravelState

from .state.travel_state_manager import (
    TravelStateManager
)

from .state.travel_state_extractor import (
    TravelStateExtractor
)

from .state.requirements import (
    TravelRequirementChecker
)


load_dotenv()


provider = create_provider()

extractor = TravelStateExtractor(provider)

manager = TravelStateManager()

checker = TravelRequirementChecker()

def process_message(
    state: TravelState,
    user_query: str
) -> TravelState:

    print("\n" + "=" * 60)

    print("USER:", user_query)

    print("\nPrevious state:")

    print(
        state.model_dump_json(indent=2)
    )

    extraction = extractor.extract(
        current_state=state,
        user_query=user_query
    )

    print("\nLLM extraction:")

    print(
        extraction.model_dump_json(
            indent=2,
            exclude_unset=True
        )
    )

    if extraction.action == "clarify":

        print(
            "\nClarification:",
            extraction.clarification
        )

        return state

    if extraction.action == "no_change":

        print("\nNo state changes required.")

        return state

    update = extractor.resolve_update(
        current_state=state,
        extraction=extraction
    )

    print("\nResolved update:")

    print(
        update.model_dump_json(
            indent=2,
            exclude_unset=True
        )
    )

    updated_state = manager.apply_update(
        current_state=state,
        update=update
    )

    changes = manager.get_changes(
        state,
        updated_state
    )

    print("\nChanges:", changes)

    print("\nUpdated state:")

    print(
        updated_state.model_dump_json(indent=2)
    )

    print(
        "\nMissing fields:",
        checker.get_missing_fields(updated_state)
    )

    print(
        "Ready for planning:",
        checker.is_ready(updated_state)
    )

    clarification = checker.build_clarification(
        updated_state
    )

    if clarification:

        print(
            "Missing information:",
            clarification
        )

    return updated_state


def main():

    state = TravelState()

    while True:

        user_query = input("\nYou: ").strip()

        if user_query.lower() == "exit":
            break

        if user_query.lower() == "reset":

            state = TravelState()

            print("State reset.")

            continue

        if not user_query:
            continue

        try:

            state = process_message(
                state,
                user_query
            )

        except Exception as exc:

            print(
                "\nError:",
                type(exc).__name__,
                str(exc)
            )

            if exc.__cause__:
                print("Cause:", exc.__cause__)

            print("Previous state preserved.")


if __name__ == "__main__":
    main()