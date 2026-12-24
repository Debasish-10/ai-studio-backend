from ..planning.models import (
    PlanExecutionResult,
    BusinessValidation,
)

from ..planning.budgeted_provider import (
    BudgetExceededError,
)

from .models import (
    TravelResponseDraft,
    SemanticEvaluation,
    EvaluationPolicy,
    HybridEvaluationResult,
)

from .deterministic_evaluator import (
    DeterministicTravelEvaluator,
)

from .llm_evaluator import (
    LLMTravelEvaluator,
    EvaluationGenerationError,
)


class HybridTravelEvaluator:

    def __init__(
        self,
        deterministic_evaluator: DeterministicTravelEvaluator,
        llm_evaluator: LLMTravelEvaluator,
        policy: EvaluationPolicy,
    ):

        self.deterministic_evaluator = (
            deterministic_evaluator
        )

        self.llm_evaluator = llm_evaluator

        self.policy = policy


    def _get_rejection_reasons(
        self,
        evaluation: SemanticEvaluation,
    ) -> list[str]:

        reasons = []

        scores = evaluation.scores

        if (
            scores.overall_score
            < self.policy.minimum_overall_score
        ):

            reasons.append(
                "Overall semantic quality is below threshold."
            )

        if (
            scores.groundedness
            < self.policy.minimum_groundedness
        ):

            reasons.append(
                "Response contains insufficiently "
                "grounded information."
            )

        if (
            scores.relevance
            < self.policy.minimum_relevance
        ):

            reasons.append(
                "Response is insufficiently relevant."
            )

        if (
            scores.instruction_following
            < self.policy.minimum_instruction_following
        ):

            reasons.append(
                "Response violates user instructions."
            )

        if any(
            issue.severity == "critical"
            for issue in evaluation.issues
        ):

            reasons.append(
                "Critical semantic issues detected."
            )

        return reasons



    def evaluate(
        self,
        user_query: str,
        draft: TravelResponseDraft,
        execution: PlanExecutionResult,
        validation: BusinessValidation,
        expected_days: int,
    ) -> HybridEvaluationResult:

        # Step 1: Deterministic evaluation

        deterministic = (
            self.deterministic_evaluator.evaluate(
                draft=draft,
                execution=execution,
                validation=validation,
                expected_days=expected_days,
            )
        )

        # Step 2: Early termination

        if not deterministic.passed:

            return HybridEvaluationResult(
                accepted=False,
                deterministic=deterministic,
                llm_evaluation_performed=False,
                rejection_reasons=[
                    issue.message
                    for issue in deterministic.issues
                    if issue.severity.value == "error"
                ],
            )

        # Step 3: Semantic evaluation

        try:

            semantic = self.llm_evaluator.evaluate(
                user_query=user_query,
                draft=draft,
                execution=execution,
                validation=validation,
            )

        except BudgetExceededError as exc:

            return HybridEvaluationResult(
                accepted=False,
                deterministic=deterministic,
                evaluation_error=str(exc),
                rejection_reasons=[
                    "Evaluation budget unavailable."
                ],
            )

        except EvaluationGenerationError as exc:

            return HybridEvaluationResult(
                accepted=False,
                deterministic=deterministic,
                llm_evaluation_performed=True,
                evaluation_error=str(exc),
                rejection_reasons=[
                    "Semantic evaluation could not be completed."
                ],
            )

        # Step 4: Apply application-level policy

        reasons = self._get_rejection_reasons(
            semantic
        )

        return HybridEvaluationResult(
            accepted=len(reasons) == 0,
            deterministic=deterministic,
            semantic=semantic,
            semantic_score=semantic.scores.overall_score,
            llm_evaluation_performed=True,
            rejection_reasons=reasons,
        )