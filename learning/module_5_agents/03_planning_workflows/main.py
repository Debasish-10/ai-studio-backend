import os

from dotenv import load_dotenv
from groq import Groq

from agent_core.providers.groq_provider import (
    GroqProvider
)

from agent_core.providers.pricing import ModelPricing

from agent_core.tools.policy import (
    ToolPermissionPolicy
)

from .tools.bootstrap import initialize_travel_tools

from .agents.react_agent import (
    create_travel_agent_config
)

from .agents.tracing_executor import (
    TracingToolExecutor
)

from .planning.executor import PlanExecutor

from .agents.plan_execute_agent import (
    PlanAndExecuteAgent
)


load_dotenv()


# Initialize shared infrastructure

provider = GroqProvider(
    client=Groq(),
    model=os.environ["GROQ_MODEL"]
)

registry = initialize_travel_tools()

config = create_travel_agent_config()

tool_executor = TracingToolExecutor(registry)

policy = ToolPermissionPolicy(
    allowed_tools=config.allowed_tools
)


# Initialize Plan Executor

plan_executor = PlanExecutor(
    executor=tool_executor,
    policy=policy,
    optional_tools=frozenset({
        "get_weather"
    })
)


# Illustrative model pricing

pricing = ModelPricing(
    input_per_million=0.50,
    output_per_million=1.00
)


# Initialize complete agent

agent = PlanAndExecuteAgent(
    provider=provider,
    registry=registry,
    executor=plan_executor,
    config=config,
    pricing=pricing
)


query = (
    "Plan a three-day trip from Kolkata to London within ₹20,000."
    "Include flights, accommodation, weather"
    "Include sightseeing."
)


result = agent.run(
    user_query=query,
    user_id="user_101",
    thread_id="thread_travel_001"
)


print("\nFINAL AGENT RESULT")

print(result.model_dump_json(indent=2))

