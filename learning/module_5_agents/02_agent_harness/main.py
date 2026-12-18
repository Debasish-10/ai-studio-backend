import os

from dotenv import load_dotenv
from groq import Groq

from config import AgentConfig
from agent.runner import AgentRunner
from providers.groq_provider import GroqProvider
from tools.bootstrap import initialize_tools
from tools.executor import ToolExecutor
from tools.policy import ToolPermissionPolicy
from providers.pricing import ModelPricing




load_dotenv()

registry = initialize_tools()

executor = ToolExecutor(registry)

provider = GroqProvider(
    client=Groq(),
    model=os.environ["GROQ_MODEL"]
)

pricing = ModelPricing(
    input_per_million=0.50,
    output_per_million=1.00
)

config = AgentConfig(
    name="General Assistant",

    system_prompt=(
        "You are a helpful assistant. "
        "Use available tools when necessary. "
        "Never fabricate tool results."
    ),

    allowed_tools={
        "get_weather",
        "calculator",
        "convert_currency"
    },

    max_tool_rounds=4,
    max_tool_calls=10,
    max_completion_tokens=2048,
    max_total_tokens=10000,
    max_cost_usd=0.01
)

runner = AgentRunner(
    provider=provider,
    registry=registry,
    executor=executor,
    config=config,
    pricing=pricing
)

result = runner.run(
    user_query=(
        "Convert 100 USD to INR using the currency tool. "
        "Then use the calculator to calculate 18% "
        "of the converted amount."
    ),
    user_id="user_101",
    thread_id="thread_001"
)

print(result.model_dump_json(indent=2))

