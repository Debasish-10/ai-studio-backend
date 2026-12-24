from ..evaluation.models import TravelResponseDraft


class TravelResponseRenderer:

    @staticmethod
    def render(
        draft: TravelResponseDraft,
    ) -> str:

        lines = [
            draft.summary.strip(),
            "",
            "Expense Breakdown",
        ]

        expenses = [
            ("Flights", draft.flight_cost),
            ("Accommodation", draft.hotel_cost),
            ("Sightseeing", draft.sightseeing_cost),
        ]

        for name, amount in expenses:

            if amount is not None:

                lines.append(
                    f"- {name}: ₹{amount:,}"
                )

        if draft.total_cost is not None:

            lines.append("")
            lines.append(
                f"Total estimated cost: ₹{draft.total_cost:,}"
            )

        if draft.remaining_budget is not None:

            if draft.remaining_budget >= 0:

                lines.append(
                    f"Remaining budget: "
                    f"₹{draft.remaining_budget:,}"
                )

            else:

                lines.append(
                    f"Budget exceeded by: "
                    f"₹{abs(draft.remaining_budget):,}"
                )

        lines.append("")
        lines.append("Weather")

        lines.append(
            draft.weather
            if draft.weather
            else "Weather information unavailable."
        )

        if draft.itinerary:

            lines.append("")
            lines.append("Suggested Itinerary")

            for day in draft.itinerary:

                lines.append(f"- {day}")

        return "\n".join(lines)