import json

from .conversations.in_memory_repository import (
    InMemoryConversationRepository
)

from .conversations.exceptions import (
    ThreadNotFoundError
)

from .memory.conversation_memory import (
    ConversationMemory
)


repository = InMemoryConversationRepository()

memory = ConversationMemory(
    repository=repository
)


USER_1 = "user_1"

USER_2 = "user_2"


thread_1 = repository.create_thread(
    user_id=USER_1,
    title="Bengaluru Trip"
)

thread_2 = repository.create_thread(
    user_id=USER_1,
    title="Goa Trip"
)

def add_turn(
    user_id: str,
    thread_id: str,
    user_message: str,
    assistant_message: str
):

    run = repository.start_run(
        user_id=user_id,
        thread_id=thread_id,
        agent_name="Travel Agent",
        user_query=user_message
    )

    repository.complete_run(
        user_id=user_id,
        run_id=run.run_id,
        assistant_response=assistant_message
    )

    return run.run_id


def display_memory(
    user_id: str,
    thread_id: str
):

    messages = memory.get_llm_messages(
        user_id=user_id,
        thread_id=thread_id
    )

    print(
        json.dumps(
            messages,
            indent=2,
            ensure_ascii=False
        )
    )

    print("Messages:", len(messages))

    print(
        "Completed turns:",
        memory.count_turns(
            user_id,
            thread_id
        )
    )

    return messages


def main():
    print("\nEXPERIMENT 2")

    add_turn(
        USER_1,
        thread_1.thread_id,
        "Plan a trip to Bengaluru.",
        "What is your budget?"
    )

    messages = display_memory(
        USER_1,
        thread_1.thread_id
    )

    assert len(messages) == 2
    print("\nEXPERIMENT 3")

    add_turn(
        USER_1,
        thread_1.thread_id,
        "15000",
        "How many days?"
    )

    add_turn(
        USER_1,
        thread_1.thread_id,
        "Three days.",
        "Where are you travelling from?"
    )

    add_turn(
        USER_1,
        thread_1.thread_id,
        "Kolkata.",
        "Your travel requirements are complete."
    )

    messages = display_memory(
        USER_1,
        thread_1.thread_id
    )

    assert len(messages) == 8

    assert memory.count_turns(
        USER_1,
        thread_1.thread_id
    ) == 4

    print("\nEXPERIMENT 4")

    last_turn = memory.get_last_turn(
        USER_1,
        thread_1.thread_id
    )

    assert last_turn is not None

    print(
        last_turn.model_dump_json(indent=2)
    )

    assert (
        last_turn.user_message.content
        == "Kolkata."
    )

    print("\nEXPERIMENT 5")

    recent = memory.get_recent_llm_messages(
        user_id=USER_1,
        thread_id=thread_1.thread_id,
        limit=2
    )

    print(
        json.dumps(recent, indent=2)
    )

    assert len(recent) == 4

    assert recent[0]["content"] == "Three days."

    # print("\nEXPERIMENT 6")

    # failed_run = repository.start_run(
    #     user_id=USER_1,
    #     thread_id=thread_1.thread_id,
    #     agent_name="Travel Agent",
    #     user_query="Change my budget to 50000."
    # )

    # repository.fail_run(
    #     user_id=USER_1,
    #     run_id=failed_run.run_id,
    #     error="Simulated provider failure."
    # )

    # stored_messages = repository.get_messages(
    #     USER_1,
    #     thread_1.thread_id
    # )

    # memory_messages = display_memory(
    #     USER_1,
    #     thread_1.thread_id
    # )

    # print(
    #     "Stored messages:",
    #     len(stored_messages)
    # )

    # print(
    #     "Memory messages:",
    #     len(memory_messages)
    # )

    # assert len(stored_messages) == 9

    # assert len(memory_messages) == 8

    # assert all(
    #     "50000" not in message["content"]
    #     for message in memory_messages
    # )
    print("\nEXPERIMENT 7")

    active_run = repository.start_run(
        user_id=USER_1,
        thread_id=thread_1.thread_id,
        agent_name="Travel Agent",
        user_query="Increase my budget."
    )

    repository.complete_run(
        user_id=USER_1,
        run_id=active_run.run_id,
        assistant_response=(
            "By how much should I increase your budget?"
        )
    )

    history = memory.get_llm_messages(
        USER_1,
        thread_1.thread_id
    )


    print(
        json.dumps(history, indent=2)
    )

    # assert len(history) == 8

    # assert all(
    #     message["content"] != "Increase my budget."
    #     for message in history
    # )

    # messages = [
    #     {
    #         "role": "system",
    #         "content": "You are a travel assistant."
    #     },
    #     *history,
    #     {
    #         "role": "user",
    #         "content": "Increase my budget."
    #     }
    # ]

    # print(
    #     json.dumps(messages, indent=2)
    # )

    # assert len(messages) == 10

    # repository.complete_run(
    #     user_id=USER_1,
    #     run_id=active_run.run_id,
    #     assistant_response=(
    #         "By how much should I increase your budget?"
    #     )
    # )

    print("\nEXPERIMENT 8")

    recent = memory.get_recent_llm_messages(
        USER_1,
        thread_1.thread_id,
        limit=1
    )

    messages = [
        *recent,
        {
            "role": "user",
            "content": "5000"
        }
    ]

    print(
        json.dumps(messages, indent=2)
    )

    assert len(messages) == 3

    print("\nEXPERIMENT 9")

    add_turn(
        USER_1,
        thread_2.thread_id,
        "Plan a trip to Goa.",
        "What is your travel budget?"
    )

    thread_1_messages = memory.get_llm_messages(
        USER_1,
        thread_1.thread_id
    )

    thread_2_messages = memory.get_llm_messages(
        USER_1,
        thread_2.thread_id
    )

    print(
        "Thread 1 messages:",
        len(thread_1_messages)
    )

    print(
        "Thread 2 messages:",
        len(thread_2_messages)
    )

    assert len(thread_1_messages) == 10

    assert len(thread_2_messages) == 2

    assert all(
        "Goa" not in message["content"]
        for message in thread_1_messages
    )

    # print("\nEXPERIMENT 10")

    # try:

    #     memory.get_llm_messages(
    #         USER_2,
    #         thread_1.thread_id
    #     )

    # except ThreadNotFoundError as exc:

    #     print("Access blocked:", exc)

    # else:

    #     raise AssertionError(
    #         "Unauthorized memory access allowed."
    #     )
    print("\nEXPERIMENT 11")

    messages = memory.get_llm_messages(
        USER_1,
        thread_1.thread_id
    )

    messages[0]["content"] = "Modified externally"

    fresh_messages = memory.get_llm_messages(
        USER_1,
        thread_1.thread_id
    )

    print(fresh_messages[0])

    assert (
        fresh_messages[0]["content"]
        == "Plan a trip to Bengaluru."
    )

    print("\nEXPERIMENT 12")

    try:

        memory.get_recent_turns(
            USER_1,
            thread_1.thread_id,
            limit=0
        )

    except ValueError as exc:

        print("Validation error:", exc)

    else:

        raise AssertionError(
            "Invalid limit was accepted."
        )

if __name__ == "__main__":
    main()
