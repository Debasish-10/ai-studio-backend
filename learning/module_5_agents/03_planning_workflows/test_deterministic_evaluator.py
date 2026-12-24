from agent_core.tools.executor import ToolExecutor
from agent_core.tools.policy import ToolPermissionPolicy

from .agents.react_agent import (
    create_travel_agent_config,
)

from .tools.bootstrap import initialize_travel_tools

from .planning.executor import PlanExecutor
from .planning.validator import TravelPlanValidator

from .evaluation.models import TravelResponseDraft

from .evaluation.deterministic_evaluator import (
    DeterministicTravelEvaluator,
)

from .fixtures import plan


registry = initialize_travel_tools()

config = create_travel_agent_config()

tool_executor = ToolExecutor(registry)

permission_policy = ToolPermissionPolicy(
    allowed_tools=config.allowed_tools
)

executor = PlanExecutor(
    executor=tool_executor,
    policy=permission_policy,
    optional_tools=frozenset({"get_weather"}),
)

validator = TravelPlanValidator()

evaluator = DeterministicTravelEvaluator()


test_plan = plan.model_copy(deep=True)

test_plan.constraints.budget = 15000

for step in test_plan.steps:

    if step.tool_name == "search_hotels":

        step.tool_name = "search_budget_hotels"


execution = executor.execute(test_plan)

validation = validator.validate(
    test_plan,
    execution,
)


print("\n========== TRUSTED RESULTS ==========")

print(validation.model_dump_json(indent=2))

weather_task = next(
    task
    for task in execution.tasks
    if task.tool_name == "get_weather"
)

weather = (
    str(weather_task.result.data)
    if weather_task.result
    and weather_task.result.success
    else None
)

def evaluate_draft(
    experiment_name: str,
    draft: TravelResponseDraft,
):

    print(f"\n========== {experiment_name} ==========")

    result = evaluator.evaluate(
        draft=draft,
        execution=execution,
        validation=validation,
        expected_days=3,
    )

    print("Passed:", result.passed)
    print("Score:", result.score)
    print("Errors:", result.error_count)
    print("Warnings:", result.warning_count)

    for issue in result.issues:

        print("\nIssue:", issue.code)
        print("Field:", issue.field)
        print("Message:", issue.message)
        print("Expected:", issue.expected)
        print("Actual:", issue.actual)

    return result



valid_draft = TravelResponseDraft(
    summary=(
        "Your three-day Bengaluru trip "
        "fits within the available budget."
    ),
    flight_cost=10000,
    hotel_cost=2400,
    sightseeing_cost=2000,
    total_cost=14400,
    remaining_budget=600,
    weather=weather,
    itinerary=[
        "Day 1: Arrive in Bengaluru.",
        "Day 2: Explore local attractions.",
        "Day 3: Return to Kolkata.",
    ],
)


draft = valid_draft.model_copy(deep=True)

draft.summary = (
    "Your luxury trip to London includes "
    "a complimentary five-star hotel stay."
)

draft.itinerary = [
    "Day 1: Visit the Eiffel Tower.",
    "Day 2: Explore New York.",
    "Day 3: Visit Singapore.",
]

result = evaluate_draft(
    "EXPERIMENT 8",
    draft,
)