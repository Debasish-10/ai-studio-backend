import hashlib
import json

from .models import ExecutionPlan


class PlanFingerprinter:

    def normalize(
        self,
        plan: ExecutionPlan,
    ) -> dict:

        normalized_steps = []

        for step in sorted(
            plan.steps,
            key=lambda step: step.id,
        ):

            normalized_steps.append({
                "id": step.id,
                "tool_name": step.tool_name,
                "arguments": step.arguments,
                "depends_on": sorted(step.depends_on),
            })

        return {
            "constraints": plan.constraints.model_dump(
                mode="json"
            ),
            "steps": normalized_steps,
        }

    def generate(
        self,
        plan: ExecutionPlan,
    ) -> str:

        normalized_plan = self.normalize(plan)

        serialized_plan = json.dumps(
            normalized_plan,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )

        return hashlib.sha256(
            serialized_plan.encode("utf-8")
        ).hexdigest()