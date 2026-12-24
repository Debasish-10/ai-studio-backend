from .models import (
    ExecutionPlan,
    PlanExecutionResult,
    BusinessValidation,
    TaskStatus
)


class TravelPlanValidator:

    def validate(
        self,
        plan: ExecutionPlan,
        execution: PlanExecutionResult
    ) -> BusinessValidation:

        budget = plan.constraints.budget

        issues = []
        total_cost = None

        cost_tasks = [
            task
            for task in execution.tasks
            if (
                task.tool_name == "calculate_trip_cost"
                and task.status == TaskStatus.COMPLETED
            )
        ]

        if len(cost_tasks) == 1:

            cost_task = cost_tasks[0]

            data = cost_task.result.data

            if (
                isinstance(data, dict)
                and type(data.get("total_cost")) is int
                and data["total_cost"] >= 0
            ):

                total_cost = data["total_cost"]

        if len(cost_tasks) > 1:

            issues.append(
                "Multiple cost calculations found"
            )

        if budget is None:

            return BusinessValidation(
                total_cost=total_cost,
                issues=issues
            )

        if total_cost is None:

            issues.append(
                "Unable to verify total trip cost"
            )

            return BusinessValidation(
                budget=budget,
                issues=issues
            )

        remaining_budget = budget - total_cost

        within_budget = remaining_budget >= 0

        if not within_budget:

            issues.append(
                "Travel plan exceeds user budget"
            )

        return BusinessValidation(
            total_cost=total_cost,
            budget=budget,
            remaining_budget=remaining_budget,
            within_budget=within_budget,
            issues=issues
        )