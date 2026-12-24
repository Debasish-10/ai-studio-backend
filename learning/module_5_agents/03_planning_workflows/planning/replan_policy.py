from .models import (
    ReplanAction,
    ReplanDecision,
    ReplanConfig,
    PlanExecutionResult,
    BusinessValidation,
    TaskStatus
)

from .models import FeasibilityResult


class ReplanningPolicy:

    def __init__(
        self,
        config: ReplanConfig
    ):

        self.config = config

    def evaluate(
        self,
        execution: PlanExecutionResult,
        validation: BusinessValidation,
        replan_count: int,
        budget_violation: str | None = None,
        missing_information: list[str] | None = None,
        feasibility: FeasibilityResult | None = None
    ) -> ReplanDecision:

        # 1. Respect existing resource budgets

        if budget_violation:

            return ReplanDecision(
                action=ReplanAction.STOP,
                reason=budget_violation
            )

        # 2. Reject unauthorized execution

        for task in execution.tasks:

            if (
                task.result is not None
                and task.result.error_code
                == "TOOL_ACCESS_DENIED"
            ):

                return ReplanDecision(
                    action=ReplanAction.STOP,
                    reason="Unauthorized tool execution"
                )

        # 3. Request missing information

        if missing_information:

            return ReplanDecision(
                action=ReplanAction.CLARIFY,
                reason="Required information is missing",
                feedback=missing_information
            )

        if feasibility and feasibility.feasible is False:

            return ReplanDecision(
                action=ReplanAction.STOP,
                reason=feasibility.reason,
                feedback=(
                    [
                        f"Minimum known cost: "
                        f"{feasibility.minimum_known_cost} INR"
                    ]
                    if feasibility.minimum_known_cost is not None
                    else []
                ),
            )

        # 4. Determine whether replanning is required

        feedback = list(validation.issues)

        if execution.status == "failed":

            failed_tasks = [
                task
                for task in execution.tasks
                if task.status == TaskStatus.FAILED
            ]

            for task in failed_tasks:

                feedback.append(
                    f"Task {task.step_id} failed: "
                    f"{task.tool_name}"
                )

            if not feedback:

                feedback.append(
                    "Mandatory task execution failed"
                )

        # 5. Check business constraints

        if validation.within_budget is False:

            feedback.append(
                f"Current cost: "
                f"{validation.total_cost} INR"
            )

            feedback.append(
                f"Maximum budget: "
                f"{validation.budget} INR"
            )

        # 6. Complete if no blocking issues remain

        if not feedback:

            return ReplanDecision(
                action=ReplanAction.COMPLETE,
                reason="No blocking issues remain"
            )

        # 7. Check maximum replanning attempts

        if replan_count >= self.config.max_replans:

            return ReplanDecision(
                action=ReplanAction.STOP,
                reason="Maximum replanning attempts reached",
                feedback=feedback
            )

        # 8. Replanning is permitted

        return ReplanDecision(
            action=ReplanAction.REPLAN,
            reason="Execution requires a revised plan",
            feedback=feedback
        )