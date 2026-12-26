import os

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field

import json





load_dotenv()


client = OpenAI(
    api_key=os.environ["GEMINI_API_KEY"],
    base_url=(
        "https://generativelanguage.googleapis.com/"
        "v1beta/openai/"
    ),
    max_retries=0,
    timeout=30.0,
)


MODEL = os.environ["GEMINI_MODEL"]


def get_weather(city: str) -> dict:

    return {
        "city": city,
        "temperature": 26,
        "condition": "Sunny",
        "unit": "Celsius",
    }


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

TOOLS.append({
    "type": "function",
    "function": {
        "name": "convert_currency",
        "description": (
            "Convert an amount between currencies."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "amount": {
                    "type": "number",
                },
                "from_currency": {
                    "type": "string",
                },
                "to_currency": {
                    "type": "string",
                },
            },
            "required": [
                "amount",
                "from_currency",
                "to_currency",
            ],
        },
    },
})

messages = [
    {
        "role": "system",
        "content": (
            "Use the available tools for weather "
            "and currency conversion requests."
        ),
    },
    {
        "role": "user",
        "content": (
            "What is the weather in Kolkata "
            "and convert 100 USD to INR?"
        ),
    },
]


response = client.chat.completions.create(
    model=MODEL,
    messages=messages,
    tools=TOOLS,
    tool_choice="auto",
    max_tokens=1024,
)


message = response.choices[0].message


print(
    "Number of tool calls:",
    len(message.tool_calls or []),
)


for call in message.tool_calls or []:

    print("\nTool ID:", call.id)

    print("Tool name:", call.function.name)

    print("Arguments:", call.function.arguments)


print(
    "\nFinish reason:",
    response.choices[0].finish_reason,
)