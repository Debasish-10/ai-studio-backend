from agent_core.tools.executor import ToolExecutor

from agent_core.tools.policy import (
    ToolPermissionPolicy
)

from .fixtures import plan

from .tools.bootstrap import initialize_travel_tools

from .agents.react_agent import (
    create_travel_agent_config
)

from .planning.executor import PlanExecutor

from .planning.validator import TravelPlanValidator

from .planning.models import (
    ReplanConfig,
    ReplanAction
)

from .planning.replan_policy import (
    ReplanningPolicy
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
    optional_tools=frozenset({
        "get_weather"
    })
)


validator = TravelPlanValidator()


replan_config = ReplanConfig(
    max_replans=2
)


replan_policy = ReplanningPolicy(
    config=replan_config
)

test_plan = plan.model_copy(deep=True)

test_plan.constraints.budget = 15000

test_plan.steps[1].tool_name = (
    "search_budget_hotels"
)

execution = plan_executor.execute(test_plan)

validation = validator.validate(
    test_plan,
    execution
)

decision = replan_policy.evaluate(
    execution=execution,
    validation=validation,
    replan_count=2
)

print(decision.model_dump_json(indent=2))

assert validation.total_cost == 14400

assert decision.action == ReplanAction.COMPLETE