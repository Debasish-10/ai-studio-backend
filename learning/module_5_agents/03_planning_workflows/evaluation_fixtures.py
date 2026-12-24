from agent_core.tools.executor import ToolExecutor

from agent_core.tools.policy import ToolPermissionPolicy

from .agents.react_agent import (
    create_travel_agent_config,
)

from .tools.bootstrap import initialize_travel_tools

from .planning.executor import PlanExecutor

from .planning.validator import TravelPlanValidator

from .evaluation.models import TravelResponseDraft

from .fixtures import plan


def create_evaluation_fixture():

    registry = initialize_travel_tools()

    config = create_travel_agent_config()

    executor = PlanExecutor(
        executor=ToolExecutor(registry),
        policy=ToolPermissionPolicy(
            allowed_tools=config.allowed_tools,
        ),
        optional_tools=frozenset({"get_weather"}),
    )

    test_plan = plan.model_copy(deep=True)

    test_plan.constraints.budget = 15000

    for step in test_plan.steps:

        if step.tool_name == "search_hotels":

            step.tool_name = "search_budget_hotels"

    execution = executor.execute(test_plan)

    validation = TravelPlanValidator().validate(
        test_plan,
        execution,
    )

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

    draft = TravelResponseDraft(
        summary=(
            "A three-day trip from Kolkata to Bengaluru "
            "is estimated to cost INR 14400 within "
            "your INR 15000 budget."
        ),
        flight_cost=10000,
        hotel_cost=2400,
        sightseeing_cost=2000,
        total_cost=14400,
        remaining_budget=600,
        weather=weather,
        itinerary=[
            "Day 1: Travel from Kolkata to Bengaluru "
            "and check into the accommodation.",

            "Day 2: Explore the available local "
            "attractions within the sightseeing budget.",

            "Day 3: Check out and return to Kolkata.",
        ],
    )

    user_query = (
        "Plan a three-day trip from Kolkata to "
        "Bengaluru within 15000 INR. "
        "Include flights, accommodation, sightseeing, "
        "weather, expense breakdown and a day-wise "
        "itinerary."
    )

    return user_query, draft, execution, validation