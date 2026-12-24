import json
import re

from time import perf_counter
from typing import Any

from agent_core.tools.executor import ToolExecutor
from agent_core.tools.policy import ToolPermissionPolicy

from .models import (
    PlanStep,
    ExecutionPlan,
    TaskExecution,
    TaskStatus,
    PlanExecutionResult
)

from agent_core.agent.context import ExecutionContext

from .dependencies import DependencyResolver


class PlanExecutor:

    def __init__(
        self,
        executor: ToolExecutor,
        policy: ToolPermissionPolicy,
        optional_tools: frozenset[str] = frozenset()
        
    ):

        self.executor = executor

        self.policy = policy

        self.optional_tools = optional_tools

        self.dependency_resolver = DependencyResolver()


    def _resolve_arguments(
        self,
        step: PlanStep,
        step_results: dict[int, Any]
    ) -> dict:

        resolved_arguments = {}

        for key, value in step.arguments.items():

            # Direct argument
            if (
                not isinstance(value, str)
                or not value.startswith("$step_")
            ):

                resolved_arguments[key] = value

                continue

            # Reference argument
            match = re.fullmatch(
                r"\$step_(\d+)\.(\w+)",
                value
            )

            if not match:

                raise ValueError(
                    f"Invalid reference: {value}"
                )

            step_id = int(match.group(1))

            field_name = match.group(2)

            # Validate declared dependency
            if step_id not in step.depends_on:

                raise ValueError(
                    f"Undeclared dependency: {step_id}"
                )

            # Check previous result availability
            if step_id not in step_results:

                raise ValueError(
                    f"Missing result for step {step_id}"
                )

            previous_result = step_results[step_id]

            if (
                not isinstance(previous_result, dict)
                or field_name not in previous_result
            ):

                raise ValueError(
                    f"Missing output field: {field_name}"
                )

            resolved_arguments[key] = (
                previous_result[field_name]
            )

        return resolved_arguments


    def _execute_step(
        self,
        step: PlanStep,
        task: TaskExecution,
        step_results: dict[int, Any],
        context: ExecutionContext | None = None
    ) -> None:

        start_time = perf_counter()

        task.status = TaskStatus.RUNNING

        print(
            f"Executing Step {step.id}: "
            f"{step.tool_name}"
        )

        try:

            # Resolve arguments
            arguments = self._resolve_arguments(
                step,
                step_results
            )

            task.resolved_arguments = arguments

            print("Resolved arguments:", arguments)

            if context is not None:
                context.record_tool_call()

            # Reuse existing Tool Executor
            result = self.executor.execute(
                tool_name=step.tool_name,
                raw_arguments=json.dumps(arguments),
                policy=self.policy
            )

            task.result = result

            # Handle tool failure
            if not result.success:

                task.status = TaskStatus.FAILED

                task.error = result.error

                return

            # Store successful result
            step_results[step.id] = result.data

            task.status = TaskStatus.COMPLETED

        except (ValueError, TypeError) as error:

            task.status = TaskStatus.FAILED

            task.error = str(error)

        finally:

            task.duration_ms = round(
                (perf_counter() - start_time) * 1000,
                2
            )

            print("Status:", task.status.value)


    def _can_continue_after_failure(
        self,
        task: TaskExecution
    ) -> bool:

        if task.tool_name not in self.optional_tools:

            return False

        if task.result is None:

            return False

        return task.result.error_code == "TOOL_ERROR"


    def execute(
        self,
        plan: ExecutionPlan,
        context: ExecutionContext | None = None
    ) -> PlanExecutionResult:

        start_time = perf_counter()

        step_results: dict[int, Any] = {}

        warnings = []

        ordered_steps = self.dependency_resolver.resolve(
        plan
        )

        # Initialize every task as pending
        tasks = [
            TaskExecution(
                step_id=step.id,
                tool_name=step.tool_name
            )
            for step in ordered_steps
        ]

        for step, task in zip(ordered_steps, tasks):

            missing_dependencies = [
                dependency
                for dependency in step.depends_on
                if dependency not in step_results
            ]

            # Skip only tasks with unavailable inputs

            if missing_dependencies:

                task.status = TaskStatus.SKIPPED

                task.error = (
                    f"Unavailable dependencies: "
                    f"{missing_dependencies}"
                )

                warnings.append(
                    f"Step {step.id} skipped"
                )

                continue

            # Execute eligible task

            self._execute_step(
                step,
                task,
                step_results,
                context
            )

            if task.status == TaskStatus.FAILED:

                if self._can_continue_after_failure(
                    task
                ):

                    warnings.append(
                        f"Optional tool failed: "
                        f"{step.tool_name}"
                    )

                else:

                    warnings.append(
                        f"Mandatory task failed: "
                        f"{step.tool_name}"
                    )     
        # Calculate execution statistics

        completed_tasks = sum(
            task.status == TaskStatus.COMPLETED
            for task in tasks
        )

        failed_tasks = sum(
            task.status == TaskStatus.FAILED
            for task in tasks
        )

        skipped_tasks = sum(
            task.status == TaskStatus.SKIPPED
            for task in tasks
        )

        # Determine overall execution status

        mandatory_failure = any(

            (
                task.status == TaskStatus.FAILED
                and not self._can_continue_after_failure(
                    task
                )
            )

            or

            (
                task.status == TaskStatus.SKIPPED
                and task.tool_name not in self.optional_tools
            )

            for task in tasks
        )

        if mandatory_failure:

            status = "failed"

        elif failed_tasks > 0 or skipped_tasks > 0:

            status = "partial"

        else:

            status = "completed"

        return PlanExecutionResult(
            goal=plan.goal,
            status=status,
            tasks=tasks,
            total_tasks=len(tasks),
            completed_tasks=completed_tasks,
            failed_tasks=failed_tasks,
            skipped_tasks=skipped_tasks,
            warnings=warnings,
            duration_ms=round(
                (perf_counter() - start_time) * 1000,
                2
            )
        )