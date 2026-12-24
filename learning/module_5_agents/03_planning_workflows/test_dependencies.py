from agent_core.tools.executor import ToolExecutor
from agent_core.tools.policy import ToolPermissionPolicy

from .tools.bootstrap import initialize_travel_tools
from .agents.react_agent import create_travel_agent_config

from .planning.models import ExecutionPlan, PlanStep
from .planning.executor import PlanExecutor
from .planning.dependencies import DependencyResolver

from .fixtures import plan


registry = initialize_travel_tools()

config = create_travel_agent_config()

tool_executor = ToolExecutor(registry)

policy = ToolPermissionPolicy(
    allowed_tools=config.allowed_tools
)

plan_executor = PlanExecutor(
    executor=tool_executor,
    policy=policy,
    optional_tools=frozenset({"get_weather"})
)

resolver = DependencyResolver()


# Manually constructed execution plan


multi_level_plan = plan.model_copy(deep=True)

multi_level_plan.steps[3].depends_on = [1]

levels = resolver.resolve_levels(
    multi_level_plan
)

for index, level in enumerate(levels, start=1):

    print(
        f"Level {index}:",
        [step.id for step in level]
    )