import os
import json

from dotenv import load_dotenv

from groq import Groq

from openai import OpenAI

from agent_core.providers.base import LLMProvider

from agent_core.providers.groq_provider import (
    GroqProvider,
)

from agent_core.providers.gemini_provider import (
    GeminiProvider,
)


load_dotenv()

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": (
                "Get current weather for a city."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                    },
                },
                "required": ["city"],
            },
        },
    },
]


groq_provider = GroqProvider(
    client=Groq(
        max_retries=0,
        timeout=30.0,
    ),
    model=os.environ["GROQ_MODEL"],
)


gemini_provider = GeminiProvider(
    client=OpenAI(
        api_key=os.environ["GEMINI_API_KEY"],
        base_url=(
            "https://generativelanguage.googleapis.com/"
            "v1beta/openai/"
        ),
        max_retries=0,
        timeout=30.0,
    ),
    model=os.environ["GEMINI_MODEL"],
)


def test_provider(
    provider: LLMProvider,
):

    messages = [
        {
            "role": "system",
            "content": "You are an AI engineering tutor.",
        },
        {
            "role": "user",
            "content": (
                "Explain short-term agent memory "
                "in two sentences."
            ),
        },
    ]

    response = provider.invoke(
        messages=messages,
        tools=[],
        max_completion_tokens=1024,
    )

    print("\n========== PROVIDER ==========")

    print(type(provider).__name__)

    print("\nContent:", response.content)

    print(
        "Finish reason:",
        response.finish_reason,
    )

    print("Tool calls:", response.tool_calls)

    print("Usage:", response.usage)

    return response


def run_tool_experiment(
    provider: LLMProvider,
):

    messages = [
        {
            "role": "system",
            "content": (
                "Use the weather tool to answer "
                "current weather requests."
            ),
        },
        {
            "role": "user",
            "content": (
                "What is the weather in Kolkata?"
            ),
        },
    ]

    response = provider.invoke(
        messages=messages,
        tools=TOOLS,
        max_completion_tokens=1024,
    )

    print("\nProvider:", type(provider).__name__)

    print("Finish reason:", response.finish_reason)

    print("Usage:", response.usage)

    for call in response.tool_calls:

        print("ID:", call.id)

        print("Name:", call.name)

        print("Arguments:", call.arguments)

    print(
        "Assistant message preserved:",
        response.assistant_message is not None,
    )

    return messages, response

if __name__ == "__main__":

    provider = groq_provider

    messages, response = run_tool_experiment(
        provider
    )

    if response.tool_calls:

        assert response.assistant_message is not None

        messages.append(
            response.assistant_message
        )

        for call in response.tool_calls:

            arguments = json.loads(
                call.arguments
            )

            if call.name == "get_weather":

                result = {
                    "city": arguments["city"],
                    "temperature": 26,
                    "condition": "Sunny",
                    "unit": "Celsius",
                }

            else:

                result = {
                    "error": "Unknown tool"
                }

            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": json.dumps(result),
            })

        final_response = provider.invoke(
            messages=messages,
            tools=TOOLS,
            max_completion_tokens=1024,
        )

        print("\nFinal response:")

        print(final_response.content)

        print(
            "Finish reason:",
            final_response.finish_reason,
        )

        print(
            "Usage:",
            final_response.usage,
        )