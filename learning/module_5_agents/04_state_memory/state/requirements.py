from .models import TravelState


class TravelRequirementChecker:

    REQUIRED_FIELDS = (
        "origin",
        "destination",
        "budget",
        "duration_days",
    )

    def get_missing_fields(
        self,
        state: TravelState,
    ) -> list[str]:

        return [
            field
            for field in self.REQUIRED_FIELDS
            if getattr(state, field) is None
        ]

    def is_ready(
        self,
        state: TravelState,
    ) -> bool:

        return not self.get_missing_fields(state)


    def build_clarification(
        self,
        state: TravelState,
    ) -> str | None:

        missing = self.get_missing_fields(state)

        if not missing:
            return None

        questions = {
            "origin": (
                "Which city will you travel from?"
            ),
            "destination": (
                "Where would you like to travel?"
            ),
            "budget": (
                "What is your travel budget in INR?"
            ),
            "duration_days": (
                "How many days are you planning to travel?"
            ),
        }

        return " ".join(
            questions[field]
            for field in missing
        )