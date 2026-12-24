import os

from dotenv import load_dotenv
from groq import Groq

from agent_core.providers.groq_provider import GroqProvider
from agent_core.tools.executor import ToolExecutor
from agent_core.tools.policy import ToolPermissionPolicy

from .agents.react_agent import create_travel_agent_config
from .tools.bootstrap import initialize_travel_tools

from .planning.executor import PlanExecutor
from .planning.validator import TravelPlanValidator
from .planning.replan_policy import ReplanningPolicy
from .planning.replanner import TravelReplanner

from .planning.models import (
    ReplanConfig,
    ReplanAction,
)

from .fixtures import plan

from .planning.feasibility import FeasibilityChecker


load_dotenv()


provider = GroqProvider(
    client=Groq(),
    model=os.environ["GROQ_MODEL"],
)

registry = initialize_travel_tools()

agent_config = create_travel_agent_config()

tool_executor = ToolExecutor(registry)

permission_policy = ToolPermissionPolicy(
    allowed_tools=agent_config.allowed_tools
)

plan_executor = PlanExecutor(
    executor=tool_executor,
    policy=permission_policy,
    optional_tools=frozenset({"get_weather"}),
)

validator = TravelPlanValidator()

replan_policy = ReplanningPolicy(
    config=ReplanConfig(max_replans=2)
)

replanner = TravelReplanner(
    provider=provider,
    registry=registry,
    allowed_tools=agent_config.allowed_tools,
)

feasibility_checker = FeasibilityChecker()

user_query = (
    "Plan a 3-day trip from Kolkata to Bengaluru "
    "within 15000 INR."
)

initial_plan = plan.model_copy(deep=True)

initial_plan.constraints.budget = 12000

for step in initial_plan.steps:

    if step.tool_name == "search_budget_hotels":
        step.tool_name = "search_hotels"


print("\n========== INITIAL PLAN ==========")

for step in initial_plan.steps:
    print(step.id, step.tool_name)


execution = plan_executor.execute(initial_plan)

validation = validator.validate(
    initial_plan,
    execution,
)

print("\nInitial validation:")
print(validation.model_dump_json(indent=2))

feasibility = feasibility_checker.check(
    execution=execution,
    validation=validation,
    flight_is_fixed=True,
    cheapest_options_confirmed=False,
)

print("\nFeasibility:")
print(feasibility.model_dump_json(indent=2))


decision = replan_policy.evaluate(
    execution=execution,
    validation=validation,
    replan_count=0,
    feasibility=feasibility,
)

print("\nDecision:")
print(decision.model_dump_json(indent=2))


if decision.action == ReplanAction.REPLAN:

    revised_plan = replanner.create_revised_plan(
        user_query=user_query,
        previous_plan=initial_plan,
        execution=execution,
        validation=validation,
        decision=decision,
    )

    print("\n========== REVISED PLAN ==========")

    for step in revised_plan.steps:
        print(step.id, step.tool_name)

    revised_execution = plan_executor.execute(
        revised_plan
    )

    revised_validation = validator.validate(
        revised_plan,
        revised_execution,
    )

    print("\nRevised validation:")
    print(revised_validation.model_dump_json(indent=2))

    used_budget_hotel = any(
        task.tool_name == "search_budget_hotels"
        and task.result
        and task.result.success
        for task in revised_execution.tasks
    )

    revised_feasibility = feasibility_checker.check(
        execution=revised_execution,
        validation=revised_validation,
        flight_is_fixed=True,
        cheapest_options_confirmed=used_budget_hotel,
    )

    print("\nRevised feasibility:")
    print(revised_feasibility.model_dump_json(indent=2))

    revised_decision = replan_policy.evaluate(
        execution=revised_execution,
        validation=revised_validation,
        replan_count=1,
        feasibility=revised_feasibility,
    )

    print("\nFinal decision:")
    print(revised_decision.model_dump_json(indent=2))