from enum import Enum

from pydantic import BaseModel, Field, ConfigDict

from typing import Literal


class TravelResponseDraft(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    summary: str

    flight_cost: int | None = None

    hotel_cost: int | None = None

    sightseeing_cost: int | None = None

    total_cost: int | None = None

    remaining_budget: int | None = None

    weather: str | None = None

    itinerary: list[str] = Field(
        default_factory=list
    )


class EvaluationSeverity(str, Enum):

    ERROR = "error"

    WARNING = "warning"


class EvaluationIssue(BaseModel):

    code: str

    field: str

    severity: EvaluationSeverity

    message: str

    expected: int | str | None = None

    actual: int | str | None = None


class EvaluationResult(BaseModel):

    passed: bool

    score: int = Field(
        ge=0,
        le=100,
    )

    issues: list[EvaluationIssue] = Field(
        default_factory=list
    )

    @property
    def error_count(self) -> int:

        return sum(
            issue.severity == EvaluationSeverity.ERROR
            for issue in self.issues
        )

    @property
    def warning_count(self) -> int:

        return sum(
            issue.severity == EvaluationSeverity.WARNING
            for issue in self.issues
        )



class SemanticScores(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    relevance: int = Field(ge=1, le=5)

    groundedness: int = Field(ge=1, le=5)

    completeness: int = Field(ge=1, le=5)

    coherence: int = Field(ge=1, le=5)

    instruction_following: int = Field(ge=1, le=5)

    @property
    def overall_score(self) -> int:

        total = (
            self.relevance
            + self.groundedness
            + self.completeness
            + self.coherence
            + self.instruction_following
        )

        return total * 4


class SemanticIssue(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
    )

    criterion: Literal[
        "relevance",
        "groundedness",
        "completeness",
        "coherence",
        "instruction_following",
    ]

    severity: Literal[
        "critical",
        "major",
        "minor",
    ]

    description: str = Field(min_length=1)

    suggestion: str = Field(min_length=1)


class SemanticEvaluation(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
    )

    scores: SemanticScores

    issues: list[SemanticIssue]

    summary: str = Field(min_length=1)


class EvaluationPolicy(BaseModel):

    model_config = ConfigDict(
        frozen=True,
    )

    minimum_overall_score: int = Field(
        default=80,
        ge=0,
        le=100,
    )

    minimum_groundedness: int = Field(
        default=4,
        ge=1,
        le=5,
    )

    minimum_relevance: int = Field(
        default=4,
        ge=1,
        le=5,
    )

    minimum_instruction_following: int = Field(
        default=4,
        ge=1,
        le=5,
    )


class HybridEvaluationResult(BaseModel):

    accepted: bool

    deterministic: EvaluationResult

    semantic: SemanticEvaluation | None = None

    semantic_score: int | None = None

    llm_evaluation_performed: bool = False

    rejection_reasons: list[str] = Field(
        default_factory=list
    )

    evaluation_error: str | None = None


class OptimizationConfig(BaseModel):

    model_config = ConfigDict(
        frozen=True,
    )

    max_optimizations: int = Field(
        default=2,
        ge=0,
        le=10,
    )

    max_consecutive_no_improvement: int = Field(
        default=2,
        ge=1,
    )

    minimum_score_improvement: int = Field(
        default=4,
        ge=1,
        le=100,
    )

    max_completion_tokens: int = Field(
        default=2048,
        gt=0,
    )


class OptimizationStatus(str, Enum):

    ACCEPTED = "accepted"

    MAX_OPTIMIZATIONS = "max_optimizations"

    DUPLICATE_RESPONSE = "duplicate_response"

    NO_IMPROVEMENT = "no_improvement"

    EVALUATION_FAILED = "evaluation_failed"

    OPTIMIZATION_FAILED = "optimization_failed"

    BUDGET_EXCEEDED = "budget_exceeded"


class OptimizationIteration(BaseModel):

    iteration: int

    draft: TravelResponseDraft

    fingerprint: str

    evaluation: HybridEvaluationResult

    score_improvement: int | None = None

    cumulative_llm_calls: int

    cumulative_tokens: int


class OptimizationResult(BaseModel):

    status: OptimizationStatus

    accepted: bool

    reason: str

    final_draft: TravelResponseDraft | None = None

    best_draft: TravelResponseDraft | None = None

    best_score: int | None = None

    optimization_count: int = 0

    evaluation_count: int = 0

    iterations: list[OptimizationIteration] = Field(
        default_factory=list
    )

    llm_calls: int = 0

    total_tokens: int = 0

    estimated_cost_usd: float | None = None

    error: str | None = None


class EvaluationMode(str, Enum):

    DETERMINISTIC = "deterministic"

    HYBRID = "hybrid"

    HYBRID_OPTIMIZE = "hybrid_optimize"


class ResponsePipelineConfig(BaseModel):

    model_config = ConfigDict(
        frozen=True,
    )

    mode: EvaluationMode = (
        EvaluationMode.DETERMINISTIC
    )

    evaluation_policy: EvaluationPolicy = Field(
        default_factory=EvaluationPolicy
    )

    optimization_config: OptimizationConfig = Field(
        default_factory=OptimizationConfig
    )

    draft_completion_tokens: int = Field(
        default=2048,
        gt=0,
    )


class ResponsePipelineResult(BaseModel):

    mode: EvaluationMode

    accepted: bool

    content: str

    initial_draft: TravelResponseDraft | None = None

    final_draft: TravelResponseDraft | None = None

    deterministic: EvaluationResult | None = None

    optimization: OptimizationResult | None = None

    used_fallback: bool = False

    error: str | None = None

    llm_calls: int = 0

    total_tokens: int = 0

    duration_ms: float = 0