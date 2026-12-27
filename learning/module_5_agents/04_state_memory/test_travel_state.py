from pydantic import ValidationError

from .state.models import (
    TravelState,
    TravelStateUpdate,
)

from .state.travel_state_manager import (
    TravelStateManager,
)

from .state.requirements import (
    TravelRequirementChecker,
)


manager = TravelStateManager()

checker = TravelRequirementChecker()

def display_state(
    state: TravelState,
):

    print("\nCurrent state:")

    print(
        state.model_dump_json(
            indent=2
        )
    )

    print(
        "Missing fields:",
        checker.get_missing_fields(state),
    )

    print(
        "Ready for planning:",
        checker.is_ready(state),
    )

    clarification = checker.build_clarification(
        state
    )

    if clarification:

        print(
            "Clarification:",
            clarification,
        )


state = TravelState()

print("\n========== EXPERIMENT 2 ==========")

update = TravelStateUpdate(
    destination="Bengaluru"
)

state = manager.apply_update(
    current_state=state,
    update=update,
)

display_state(state)

assert state.destination == "Bengaluru"

assert state.origin is None

print("\n========== EXPERIMENT 3 ==========")

update = TravelStateUpdate(
    origin="Kolkata",
    duration_days=3,
)

state = manager.apply_update(
    state,
    update,
)

display_state(state)

assert state.origin == "Kolkata"

assert state.destination == "Bengaluru"

assert state.duration_days == 3

print("\n========== EXPERIMENT 4 ==========")

update = TravelStateUpdate(
    budget=15000
)

state = manager.apply_update(
    state,
    update,
)

display_state(state)

assert checker.is_ready(state)

print("\n========== EXPERIMENT 5 ==========")

previous_state = state

update = TravelStateUpdate(
    budget=20000,
    duration_days=5,
)

state = manager.apply_update(
    state,
    update,
)

display_state(state)

print(
    "Changes:",
    manager.get_changes(
        previous_state,
        state,
    ),
)

assert state.budget == 20000

assert state.duration_days == 5

assert state.destination == "Bengaluru"

assert previous_state.budget == 15000


# print("\n========== EXPERIMENT 6 ==========")

# update = TravelStateUpdate(
#     destination=None
# )

# print(
#     "Explicitly provided fields:",
#     update.model_fields_set,
# )

# print(
#     "Update payload:",
#     update.model_dump(exclude_unset=True),
# )

# state = manager.apply_update(
#     state,
#     update,
# )

# display_state(state)

# assert state.destination is None

# assert state.budget == 20000

# assert not checker.is_ready(state)

print("\n========== EXPERIMENT 7 ==========")

update = TravelStateUpdate(
    destination="Mumbai"
)

state = manager.apply_update(
    state,
    update,
)

display_state(state)

assert checker.is_ready(state)

assert state.destination == "Mumbai"

assert state.budget == 20000

assert state.duration_days == 5

# print("\n========== EXPERIMENT 8 ==========")

# try:

#     update = TravelStateUpdate(
#         budget=-5000
#     )

# except ValidationError as exc:

#     print("Expected validation error:")

#     print(exc)

# else:

#     raise AssertionError(
#         "Negative budget should be rejected."
#     )


# print("\n========== EXPERIMENT 9 ==========")

# try:

#     update = TravelStateUpdate(
#         destination="Kolkata"
#     )

#     state = manager.apply_update(
#         state,
#         update,
#     )

# except ValidationError as exc:

#     print("Expected merged-state error:")

#     print(exc)

# else:

#     raise AssertionError(
#         "Identical locations should be rejected."
#     )

# assert state.destination == "Mumbai"

# print("\n========== EXPERIMENT 10 ==========")

# try:

#     state.budget = 50000

# except ValidationError as exc:

#     print("Expected immutability error:")

#     print(exc)

print("\n========== EXPERIMENT 11 ==========")

update = TravelStateUpdate()

previous_state = state

state = manager.apply_update(
    state,
    update,
)

changes = manager.get_changes(
    previous_state,
    state,
)

print("Changes:", changes)

assert changes == {}

assert state == previous_state