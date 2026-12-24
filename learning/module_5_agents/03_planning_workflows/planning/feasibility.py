from .models import (
    FeasibilityResult,
    PlanExecutionResult,
    BusinessValidation,
    TaskStatus,
)


class FeasibilityChecker:

    def check(
        self,
        execution: PlanExecutionResult,
        validation: BusinessValidation,
        *,
        flight_is_fixed: bool = False,
        cheapest_options_confirmed: bool = False,
    ) -> FeasibilityResult:

        budget = validation.budget

        if budget is None:
            return FeasibilityResult(
                feasible=None,
                reason="No budget constraint provided.",
            )

        if (
            validation.within_budget is True
            and execution.status != "failed"
        ):
            return FeasibilityResult(
                feasible=True,
                reason="Current plan satisfies the budget.",
            )

        flight_cost = None

        for task in execution.tasks:

            if (
                task.status != TaskStatus.COMPLETED
                or not task.result
                or not task.result.success
            ):
                continue

            if task.tool_name == "search_flights":
                flight_cost = task.result.data.get(
                    "round_trip_price"
                )

        # Mandatory fixed expense
        if (
            flight_is_fixed
            and flight_cost is not None
            and flight_cost > budget
        ):
            return FeasibilityResult(
                feasible=False,
                minimum_known_cost=flight_cost,
                reason=(
                    f"Mandatory flight cost of {flight_cost} INR "
                    f"exceeds the budget of {budget} INR."
                ),
            )

        # All permitted cheaper alternatives exhausted
        if (
            cheapest_options_confirmed
            and validation.total_cost is not None
            and validation.total_cost > budget
        ):
            return FeasibilityResult(
                feasible=False,
                minimum_known_cost=validation.total_cost,
                reason=(
                    f"Cheapest available itinerary costs "
                    f"{validation.total_cost} INR, "
                    f"exceeding the budget of {budget} INR."
                ),
            )

        return FeasibilityResult(
            feasible=None,
            reason="Cheaper alternatives may still exist.",
        )