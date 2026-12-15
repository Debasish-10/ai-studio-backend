import os
from dotenv import load_dotenv
from groq import Groq
from tool_schemas import TOOLS
import json
from tools import TOOL_REGISTRY

load_dotenv()

client = Groq()

messages = [
    {
        "role": "system",
        "content": (
        "You are a helpful assistant. "
        "Use available tools when necessary. "
        "Never claim to have executed an action "
        "that you cannot perform. "
        "If a requested action requires an unavailable "
        "tool, clearly explain your limitation. "
        "Never fabricate tool results."
    )
    },
    {
        "role": "user",
        "content": "Convert 100 USD to INR using the currency tool. Then use the calculator tool to calculate 18% of the converted amount. Use both tools explicitly. Wait for the currency conversion result before calling the calculator."
    }
]


def execute_tool(tool_call):
    function_name = tool_call.function.name
    function = TOOL_REGISTRY.get(function_name)

    if function is None:
        return {"error": "Unknown tool"}

    try:
        arguments = json.loads(tool_call.function.arguments)

        return function(**arguments)

    except Exception as e:
        return {"error": str(e)}

tool_rounds = 0
max_tool_rounds = 4

while True:
    response = client.chat.completions.create(
        model=os.environ["GROQ_MODEL"],
        messages=messages,
        tools=TOOLS,
        tool_choice="auto"
    )

    message = response.choices[0].message

    if not message.tool_calls:
        print(message.content)
        break

    if tool_rounds >= max_tool_rounds:
        raise RuntimeError(
            "Maximum tool-call rounds reached."
        )

    messages.append(
        message.model_dump(
            include={"role", "content", "tool_calls"}
        )
    )

    for tool_call in message.tool_calls:

        result = execute_tool(tool_call)

        messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": json.dumps(result)
        })

    tool_rounds += 1

print(message.content)
