from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field
)

from enum import Enum
from typing import Literal

from agent_core.tools.models import ToolResult

from ..evaluation.models import ResponsePipelineResult

class PlanStep(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    id: int = Field(gt=0)

    tool_name: str = Field(min_length=1)

    description: str = Field(min_length=1)

    arguments: dict[str, Any] = Field(
        default_factory=dict
    )

    depends_on: list[int] = Field(
        default_factory=list
    )


class PlanConstraints(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    budget: int | None = Field(
        default=None,
        gt=0
    )

    currency: Literal["INR"] = "INR"

class ExecutionPlan(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    goal: str = Field(min_length=1)

    constraints: PlanConstraints = Field(
        default_factory=PlanConstraints
    )


    steps: list[PlanStep] = Field(
        min_length=1,
        max_length=10
    )


class TaskStatus(str, Enum):

    PENDING = "pending"

    RUNNING = "running"

    COMPLETED = "completed"

    FAILED = "failed"

    SKIPPED = "skipped"


class TaskExecution(BaseModel):

    step_id: int

    tool_name: str

    status: TaskStatus = TaskStatus.PENDING

    resolved_arguments: dict[str, Any] = Field(
        default_factory=dict
    )

    result: ToolResult | None = None

    error: str | None = None

    duration_ms: float = 0


class PlanExecutionResult(BaseModel):

    goal: str

    status: Literal[
        "completed",
        "partial",
        "failed"
    ]

    tasks: list[TaskExecution]

    total_tasks: int

    completed_tasks: int

    failed_tasks: int

    skipped_tasks: int

    duration_ms: float

    warnings: list[str] = Field(
        default_factory=list
    )


class BusinessValidation(BaseModel):

    total_cost: int | None = None

    budget: int | None = None

    remaining_budget: int | None = None

    within_budget: bool | None = None

    issues: list[str] = Field(
        default_factory=list
    )

    
class PlannedAgentResult(BaseModel):

    run_id: str

    status: Literal[
        "completed",
        "partial",
        "failed",
        "limit_reached",
        "incomplete"
    ]

    plan: ExecutionPlan | None = None

    execution: PlanExecutionResult | None = None

    validation: BusinessValidation | None = None

    content: str | None = None

    llm_calls: int = 0

    tool_calls: int = 0

    prompt_tokens: int = 0

    completion_tokens: int = 0

    total_tokens: int = 0

    estimated_cost_usd: float = 0.0

    cost_complete: bool = True

    usage_complete: bool = True

    duration_ms: float = 0

    error: str | None = None


class ReplanAction(str, Enum):

    COMPLETE = "complete"

    REPLAN = "replan"

    STOP = "stop"

    CLARIFY = "clarify"


class ReplanDecision(BaseModel):

    action: ReplanAction

    reason: str

    feedback: list[str] = Field(
        default_factory=list
    )


class ReplanConfig(BaseModel):

    max_replans: int = Field(
        default=2,
        ge=0
    )


class FeasibilityResult(BaseModel):
    feasible: bool | None
    reason: str
    minimum_known_cost: int | None = None


class ExecutionIteration(BaseModel):

    iteration: int

    plan_fingerprint: str

    plan: ExecutionPlan

    execution: PlanExecutionResult

    validation: BusinessValidation

    feasibility: FeasibilityResult

    decision: ReplanDecision

    cumulative_llm_calls: int

    cumulative_tool_calls: int

    cumulative_cache_hits: int

    cumulative_tokens: int

    duration_ms: float


class DynamicAgentResult(BaseModel):

    run_id: str

    status: ReplanAction

    reason: str

    plan: ExecutionPlan | None = None

    execution: PlanExecutionResult | None = None

    validation: BusinessValidation | None = None

    feasibility: FeasibilityResult | None = None

    replan_count: int = 0

    unique_plans: int = 0

    llm_calls: int = 0

    tool_calls: int = 0

    logical_tool_requests: int = 0

    cache_hits: int = 0

    prompt_tokens: int = 0

    completion_tokens: int = 0

    total_tokens: int = 0

    estimated_cost_usd: float | None = None

    usage_complete: bool = True

    cost_complete: bool = False

    duration_ms: float = 0

    content: str | None = None

    generation_retries: int = 0

    generation_failures: list[dict] = Field(
        default_factory=list
    )

    iterations: list[ExecutionIteration] = Field(
        default_factory=list
    )

    error: str | None = None

    used_fallback: bool = False
    
    response_pipeline: ResponsePipelineResult | None = None