from agent_core.providers.base import LLMProvider

from ..memory.in_memory_store import (
    InMemoryConversationStore,
)

from .stateless_agent import SYSTEM_PROMPT


class StatefulAgent:

    def __init__(
        self,
        provider: LLMProvider,
        memory_store: InMemoryConversationStore,
    ):

        self.provider = provider

        self.memory_store = memory_store

    def run(
        self,
        user_query: str,
        user_id: str,
        thread_id: str,
    ) -> str:

        # 1. Retrieve previous conversation

        history = self.memory_store.get_messages(
            user_id=user_id,
            thread_id=thread_id,
        )

        # 2. Construct current LLM context

        messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },

            *history,

            {
                "role": "user",
                "content": user_query,
            },
        ]

        print("\n========== CONTEXT ==========")

        print("User ID:", user_id)

        print("Thread ID:", thread_id)

        print("Historical messages:", len(history))

        print("Total input messages:", len(messages))

        # 3. Invoke LLM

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

        # 4. Persist completed conversational turn

        self.memory_store.append_turn(
            user_id=user_id,
            thread_id=thread_id,
            user_message=user_query,
            assistant_message=response.content,
        )

        # 5. Observe token consumption

        if response.usage:

            print(
                "Prompt tokens:",
                response.usage.prompt_tokens,
            )

            print(
                "Completion tokens:",
                response.usage.completion_tokens,
            )

            print(
                "Total tokens:",
                response.usage.total_tokens,
            )

        return response.content