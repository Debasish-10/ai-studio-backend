from collections import deque

from .models import (
    ExecutionPlan,
    PlanStep
)


class DependencyResolver:

    def resolve_levels(
        self,
        plan: ExecutionPlan
    ) -> list[list[PlanStep]]:

        steps = {}

        graph = {}

        in_degree = {}

        # 1. Initialize graph nodes

        for step in plan.steps:

            if step.id in steps:

                raise ValueError(
                    f"Duplicate task ID: {step.id}"
                )

            steps[step.id] = step

            graph[step.id] = []

            in_degree[step.id] = 0

        # 2. Build dependency graph

        for step in plan.steps:

            seen_dependencies = set()

            for dependency in step.depends_on:

                if dependency not in steps:

                    raise ValueError(
                        f"Unknown dependency: {dependency}"
                    )

                if dependency == step.id:

                    raise ValueError(
                        f"Task {step.id} depends on itself"
                    )

                if dependency in seen_dependencies:

                    raise ValueError(
                        f"Duplicate dependency: {dependency}"
                    )

                seen_dependencies.add(dependency)

                graph[dependency].append(step.id)

                in_degree[step.id] += 1

        # 3. Initialize queue

        queue = deque(
            step_id
            for step_id, degree in in_degree.items()
            if degree == 0
        )

        levels = []

        processed_count = 0

        # 4. Kahn's algorithm

        while queue:

            current_level = []

            level_size = len(queue)

            for _ in range(level_size):

                step_id = queue.popleft()

                current_level.append(
                    steps[step_id]
                )

                processed_count += 1

                for dependent in graph[step_id]:

                    in_degree[dependent] -= 1

                    if in_degree[dependent] == 0:

                        queue.append(dependent)

            levels.append(current_level)

        # 5. Detect circular dependencies

        if processed_count != len(steps):

            raise ValueError(
                "Circular dependency detected"
            )

        return levels

    def resolve(
        self,
        plan: ExecutionPlan
    ) -> list[PlanStep]:

        levels = self.resolve_levels(plan)

        return [
            step
            for level in levels
            for step in level
        ]