class PlanGenerationError(Exception):
    """The model failed to generate an acceptable plan."""


class TruncatedPlanError(PlanGenerationError):
    """The model exhausted its generation capacity."""


class InvalidPlanError(PlanGenerationError):
    """The generated plan failed validation."""


class GenerationRetriesExhausted(Exception):
    """All permitted generation attempts failed."""