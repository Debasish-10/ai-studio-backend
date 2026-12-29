import re

from ..state.models import (
    PendingClarification,
    ThreadTravelState,
    TravelStateUpdate
)

class ClarificationResolver:

    REQUESTS = {

        "increase my budget": (
            "budget",
            "increase",
            "By how much should I increase your budget?"
        ),

        "reduce my budget": (
            "budget",
            "decrease",
            "By how much should I reduce your budget?"
        ),

        "decrease my budget": (
            "budget",
            "decrease",
            "By how much should I reduce your budget?"
        ),

        "change my budget": (
            "budget",
            "set",
            "What should your new budget be?"
        ),

        "extend my trip": (
            "duration_days",
            "increase",
            "By how many days should I extend your trip?"
        ),

        "reduce my trip duration": (
            "duration_days",
            "decrease",
            "By how many days should I reduce your trip?"
        ),

        "change my trip duration": (
            "duration_days",
            "set",
            "How many days should the trip be?"
        ),

        "change the number of travellers": (
            "travellers",
            "set",
            "How many people will be travelling?"
        )
    }

    CANCEL_WORDS = {
        "cancel",
        "cancel it",
        "never mind",
        "nevermind",
        "forget it",
        "leave it"
    }

    @staticmethod
    def normalize(text: str) -> str:

        text = text.casefold().strip()

        text = text.rstrip(".!?")

        return " ".join(text.split())

    def detect(
        self,
        record: ThreadTravelState,
        user_query: str
    ) -> PendingClarification | None:

        normalized = self.normalize(user_query)

        request = self.REQUESTS.get(normalized)

        if request is None:
            return None

        field, operation, question = request

        current_value = getattr(
            record.state,
            field
        )

        if (
            operation in {"increase", "decrease"}
            and current_value is None
        ):

            operation = "set"

            question = {
                "budget": (
                    "I don't have your current budget. "
                    "What should your total budget be?"
                ),
                "duration_days": (
                    "How many days should your trip be?"
                ),
                "travellers": (
                    "How many people will be travelling?"
                )
            }[field]

        return PendingClarification(
            user_id=record.user_id,
            thread_id=record.thread_id,
            field=field,
            operation=operation,
            question=question,
            state_version=record.version
        )

    def is_cancellation(
        self,
        user_query: str
    ) -> bool:

        return (
            self.normalize(user_query)
            in self.CANCEL_WORDS
        )

    @staticmethod
    def parse_value(
        user_query: str,
        field: str
    ) -> int | None:

        text = user_query.strip().casefold()

        text = text.rstrip(".!?").strip()

        if field == "budget":

            match = re.fullmatch(
                r"(?:₹\s*|inr\s*)?"
                r"([0-9]{1,12}|"
                r"[0-9]{1,3}(?:,[0-9]{3}){1,3})"
                r"\s*(k)?",
                text
            )

            if not match:
                return None

            value = int(
                match.group(1).replace(",", "")
            )

            if match.group(2):
                value *= 1000

            return value

        if field == "duration_days":

            match = re.fullmatch(
                r"([0-9]{1,6})(?:\s*days?)?",
                text
            )

        elif field == "travellers":

            match = re.fullmatch(
                r"([0-9]{1,6})"
                r"(?:\s*(?:people|person|persons|"
                r"travellers?|travelers?))?",
                text
            )

        else:
            return None

        if match is None:
            return None

        return int(match.group(1))

    @staticmethod
    def resolve(
        pending: PendingClarification,
        record: ThreadTravelState,
        value: int
    ) -> TravelStateUpdate:

        if (
            pending.user_id != record.user_id
            or pending.thread_id != record.thread_id
        ):

            raise ValueError(
                "Clarification identity mismatch."
            )

        if pending.state_version != record.version:

            raise ValueError(
                "Clarification state version mismatch."
            )

        if value <= 0:

            raise ValueError(
                "Value must be greater than zero."
            )

        current_value = getattr(
            record.state,
            pending.field
        )

        if pending.operation == "set":

            new_value = value

        else:

            if current_value is None:

                raise ValueError(
                    "Current field value is missing."
                )

            if pending.operation == "increase":

                new_value = current_value + value

            else:

                new_value = current_value - value

        return TravelStateUpdate.model_validate({
            pending.field: new_value
        })