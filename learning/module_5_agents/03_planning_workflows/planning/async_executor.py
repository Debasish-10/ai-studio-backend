import asyncio
import json
import logging

from time import perf_counter
from typing import Any

from agent_core.agent.context import ExecutionContext

from .executor import PlanExecutor

from .models import (
    PlanStep,
    ExecutionPlan,
    TaskExecution,
    TaskStatus,
    PlanExecutionResult
)


logger = logging.getLogger(__name__)

class AsyncPlanExecutor(PlanExecutor):

    def __init__(
        self,
        executor,
        policy,
        optional_tools=frozenset(),
        max_concurrency: int = 4
    ):

        super().__init__(
            executor=executor,
            policy=policy,
            optional_tools=optional_tools
        )

        if max_concurrency < 1:
            raise ValueError(
                "max_concurrency must be positive"
            )

        self.max_concurrency = max_concurrency

    async def _execute_step_async(
        self,
        step: PlanStep,
        task: TaskExecution,
        previous_results: dict[int, Any],
        semaphore: asyncio.Semaphore,
        context: ExecutionContext | None = None
    ) -> TaskExecution:

        async with semaphore:

            start_time = perf_counter()

            task.status = TaskStatus.RUNNING

            try:

                arguments = self._resolve_arguments(
                    step,
                    previous_results
                )

                task.resolved_arguments = arguments

                raw_arguments = json.dumps(arguments)

                if context is not None:
                    context.record_tool_call()

                result = await asyncio.to_thread(
                    self.executor.execute,
                    tool_name=step.tool_name,
                    raw_arguments=raw_arguments,
                    policy=self.policy
                )

                task.result = result

                if result.success:

                    task.status = TaskStatus.COMPLETED

                else:

                    task.status = TaskStatus.FAILED

                    task.error = result.error

            except Exception:

                logger.exception(
                    "Task execution failed: step_id=%s",
                    step.id
                )

                task.status = TaskStatus.FAILED

                task.error = "Task execution failed"

            finally:

                task.duration_ms = round(
                    (perf_counter() - start_time) * 1000,
                    2
                )

            return task

    async def execute_async(
        self,
        plan: ExecutionPlan,
        context: ExecutionContext | None = None
    ) -> PlanExecutionResult:

        start_time = perf_counter()

        semaphore = asyncio.Semaphore(
            self.max_concurrency
        )

        levels = (
            self.dependency_resolver.resolve_levels(plan)
        )

        step_results = {}

        warnings = []

        tasks_by_id = {
            step.id: TaskExecution(
                step_id=step.id,
                tool_name=step.tool_name
            )
            for step in plan.steps
        }

        for level_number, level in enumerate(
            levels,
            start=1
        ):

            print(f"\nExecuting Level {level_number}")

            pending_coroutines = []

            # Snapshot of previous level results
            previous_results = dict(step_results)

            for step in level:

                task = tasks_by_id[step.id]

                missing_dependencies = [
                    dependency
                    for dependency in step.depends_on
                    if dependency not in previous_results
                ]

                if missing_dependencies:

                    task.status = TaskStatus.SKIPPED

                    task.error = (
                        "Unavailable dependencies: "
                        f"{missing_dependencies}"
                    )

                    warnings.append(
                        f"Step {step.id} skipped"
                    )

                    continue

                pending_coroutines.append(
                    self._execute_step_async(
                        step=step,
                        task=task,
                        previous_results=previous_results,
                        semaphore=semaphore,
                        context=context
                    )
                )

            # Fan-out and fan-in

            completed_batch = await asyncio.gather(
                *pending_coroutines
            )

            # Aggregate results

            for task in completed_batch:

                if task.status == TaskStatus.COMPLETED:

                    step_results[task.step_id] = (
                        task.result.data
                    )

                elif task.status == TaskStatus.FAILED:

                    if self._can_continue_after_failure(
                        task
                    ):

                        warnings.append(
                            f"Optional tool failed: "
                            f"{task.tool_name}"
                        )

                    else:

                        warnings.append(
                            f"Mandatory tool failed: "
                            f"{task.tool_name}"
                        )

        tasks = list(tasks_by_id.values())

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

        elif failed_tasks or skipped_tasks:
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