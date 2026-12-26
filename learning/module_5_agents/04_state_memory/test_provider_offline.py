from unittest.mock import MagicMock

from agent_core.providers.groq_provider import (
    GroqProvider,
)

from agent_core.providers.gemini_provider import (
    GeminiProvider,
)


def create_mock_client():

    client = MagicMock()

    response = MagicMock()

    choice = MagicMock()

    choice.message.content = "Hello"

    choice.message.tool_calls = []

    choice.finish_reason = "stop"

    response.choices = [choice]

    response.usage.prompt_tokens = 20

    response.usage.completion_tokens = 10

    response.usage.total_tokens = 30

    client.chat.completions.create.return_value = (
        response
    )

    return client


def verify_provider(
    provider_class,
    expected_parameter: str,
):

    client = create_mock_client()

    provider = provider_class(
        client=client,
        model="mock-model",
    )

    response = provider.invoke(
        messages=[
            {
                "role": "user",
                "content": "Hello",
            }
        ],
        tools=[],
        max_completion_tokens=512,
    )

    request = (
        client.chat.completions.create
        .call_args.kwargs
    )

    assert request[expected_parameter] == 512

    assert "tools" not in request

    assert "tool_choice" not in request

    assert response.content == "Hello"

    assert response.finish_reason == "stop"

    assert response.tool_calls == []

    assert response.usage.total_tokens == 30

    assert response.assistant_message is None

    print(
        f"{provider_class.__name__}: PASSED"
    )


if __name__ == "__main__":

    verify_provider(
        GroqProvider,
        "max_completion_tokens",
    )

    verify_provider(
        GeminiProvider,
        "max_tokens",
    )