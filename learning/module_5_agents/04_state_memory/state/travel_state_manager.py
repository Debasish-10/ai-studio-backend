from .models import (
    TravelState,
    TravelStateUpdate,
)


class TravelStateManager:

    def apply_update(
        self,
        current_state: TravelState,
        update: TravelStateUpdate,
    ) -> TravelState:

        current_data = current_state.model_dump()

        changes = update.model_dump(
            exclude_unset=True
        )

        merged_data = {
            **current_data,
            **changes,
        }

        return TravelState.model_validate(
            merged_data
        )

    def get_changes(
        self,
        previous_state: TravelState,
        current_state: TravelState,
    ) -> dict:

        previous_data = previous_state.model_dump()

        current_data = current_state.model_dump()

        changes = {}

        for field, current_value in current_data.items():

            previous_value = previous_data.get(field)

            if previous_value != current_value:

                changes[field] = {
                    "previous": previous_value,
                    "current": current_value,
                }

        return changes


    