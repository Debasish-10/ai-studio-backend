from agent_core.providers.base import LLMProvider


SYSTEM_PROMPT = """
You are a helpful conversational assistant.

Use information available in the supplied conversation.

When asked about personal information or previously
mentioned facts, use only the supplied conversation.

If the requested information is unavailable,
clearly say that you do not have that information.

Do not invent personal details.
"""


class StatelessAgent:

    def __init__(
        self,
        provider: LLMProvider,
    ):

        self.provider = provider

    def run(
        self,
        user_query: str,
    ) -> str:

        messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": user_query,
            },
        ]

        response = self.provider.invoke(
            messages=messages,
            tools=[],
            max_completion_tokens=1024,
        )

        if response.finish_reason != "stop":

            raise RuntimeError(
                f"Unexpected finish reason: "
                f"{response.finish_reason}"
            )

        if not response.content:

            raise ValueError(
                "Model returned empty content."
            )

        return response.content