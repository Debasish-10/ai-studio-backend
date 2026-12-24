from ..planning.models import (
    PlanExecutionResult,
    BusinessValidation,
    TaskStatus,
)

from .models import (
    TravelResponseDraft,
    EvaluationResult,
    EvaluationIssue,
    EvaluationSeverity,
)


class DeterministicTravelEvaluator:

    def evaluate(
        self,
        draft: TravelResponseDraft,
        execution: PlanExecutionResult,
        validation: BusinessValidation,
        expected_days: int = 3,
    ) -> EvaluationResult:

        issues: list[EvaluationIssue] = []

        evidence = self._extract_evidence(
            execution=execution,
            validation=validation,
        )

        financial_fields = [
            "flight_cost",
            "hotel_cost",
            "sightseeing_cost",
            "total_cost",
            "remaining_budget",
        ]

        for field in financial_fields:

            expected = evidence.get(field)

            actual = getattr(draft, field)

            if expected is None:

                if actual is not None:

                    issues.append(
                        EvaluationIssue(
                            code="UNSUPPORTED_VALUE",
                            field=field,
                            severity=EvaluationSeverity.ERROR,
                            message=(
                                f"No trusted evidence for {field}."
                            ),
                            actual=actual,
                        )
                    )

                continue

            if actual is None:

                issues.append(
                    EvaluationIssue(
                        code="MISSING_REQUIRED_FIELD",
                        field=field,
                        severity=EvaluationSeverity.ERROR,
                        message=f"Missing {field}.",
                        expected=expected,
                    )
                )

                continue

            if actual != expected:

                issues.append(
                    EvaluationIssue(
                        code=f"INCORRECT_{field.upper()}",
                        field=field,
                        severity=EvaluationSeverity.ERROR,
                        message=f"Incorrect {field}.",
                        expected=expected,
                        actual=actual,
                    )
                )

        self._check_internal_consistency(
            draft=draft,
            issues=issues,
        )

        self._check_completeness(
            draft=draft,
            evidence=evidence,
            expected_days=expected_days,
            issues=issues,
        )

        return self._build_result(issues)


    def _extract_evidence(
        self,
        execution: PlanExecutionResult,
        validation: BusinessValidation,
    ) -> dict:

        evidence = {
            "flight_cost": None,
            "hotel_cost": None,
            "sightseeing_cost": None,
            "total_cost": validation.total_cost,
            "remaining_budget": validation.remaining_budget,
            "weather_available": False,
        }

        for task in execution.tasks:

            if (
                task.status != TaskStatus.COMPLETED
                or task.result is None
                or not task.result.success
            ):
                continue

            data = task.result.data

            if not isinstance(data, dict):
                continue

            if task.tool_name == "search_flights":

                evidence["flight_cost"] = data.get(
                    "round_trip_price"
                )

            elif task.tool_name in {
                "search_hotels",
                "search_budget_hotels",
            }:

                evidence["hotel_cost"] = data.get(
                    "total_price"
                )

            elif task.tool_name == "get_attractions":

                evidence["sightseeing_cost"] = data.get(
                    "estimated_cost"
                )

            elif task.tool_name == "get_weather":

                evidence["weather_available"] = bool(data)

        return evidence

    def _check_internal_consistency(
        self,
        draft: TravelResponseDraft,
        issues: list[EvaluationIssue],
    ) -> None:

        expenses = [
            draft.flight_cost,
            draft.hotel_cost,
            draft.sightseeing_cost,
        ]

        if any(value is None for value in expenses):
            return

        if draft.total_cost is None:
            return

        calculated_total = sum(
            value
            for value in expenses
            if value is not None
        )

        if calculated_total != draft.total_cost:

            issues.append(
                EvaluationIssue(
                    code="INCONSISTENT_EXPENSE_TOTAL",
                    field="total_cost",
                    severity=EvaluationSeverity.ERROR,
                    message=(
                        "Expense components do not add up "
                        "to the reported total."
                    ),
                    expected=calculated_total,
                    actual=draft.total_cost,
                )
            )

    def _check_completeness(
        self,
        draft: TravelResponseDraft,
        evidence: dict,
        expected_days: int,
        issues: list[EvaluationIssue],
    ) -> None:

        if not draft.summary.strip():

            issues.append(
                EvaluationIssue(
                    code="MISSING_SUMMARY",
                    field="summary",
                    severity=EvaluationSeverity.ERROR,
                    message="Response summary is missing.",
                )
            )

        if (
            evidence["weather_available"]
            and (
                draft.weather is None
                or not draft.weather.strip()
            )
        ):

            issues.append(
                EvaluationIssue(
                    code="MISSING_WEATHER",
                    field="weather",
                    severity=EvaluationSeverity.WARNING,
                    message=(
                        "Available weather information "
                        "was omitted."
                    ),
                )
            )

        if (
            not evidence["weather_available"]
            and draft.weather
            and draft.weather.strip()
        ):

            issues.append(
                EvaluationIssue(
                    code="UNSUPPORTED_WEATHER",
                    field="weather",
                    severity=EvaluationSeverity.ERROR,
                    message=(
                        "Weather was reported without "
                        "supporting tool evidence."
                    ),
                    actual=draft.weather,
                )
            )

        populated_days = sum(
            bool(day.strip())
            for day in draft.itinerary
        )

        if populated_days != expected_days:

            issues.append(
                EvaluationIssue(
                    code="INCOMPLETE_ITINERARY",
                    field="itinerary",
                    severity=EvaluationSeverity.WARNING,
                    message=(
                        "Itinerary does not match "
                        "the requested trip duration."
                    ),
                    expected=expected_days,
                    actual=populated_days,
                )
            )

    def _build_result(
        self,
        issues: list[EvaluationIssue],
    ) -> EvaluationResult:

        errors = sum(
            issue.severity == EvaluationSeverity.ERROR
            for issue in issues
        )

        warnings = sum(
            issue.severity == EvaluationSeverity.WARNING
            for issue in issues
        )

        score = max(
            0,
            100 - (errors * 25) - (warnings * 10),
        )

        return EvaluationResult(
            passed=errors == 0,
            score=score,
            issues=issues,
        )