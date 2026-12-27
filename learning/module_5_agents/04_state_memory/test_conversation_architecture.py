from .conversations.in_memory_repository import (
    InMemoryConversationRepository,
)

from .conversations.models import RunStatus

from .conversations.exceptions import (
    ThreadNotFoundError,
    InvalidRunTransitionError,
    ActiveRunError,
)


repository = InMemoryConversationRepository()

USER_ID = "user_101"

OTHER_USER_ID = "user_102"

print("\n========== EXPERIMENT 1 ==========")

travel_thread = repository.create_thread(
    user_id=USER_ID,
    title="Bengaluru Travel Planning",
)

print(
    travel_thread.model_dump_json(
        indent=2
    )
)

# assert travel_thread.user_id == USER_ID

print("\n========== EXPERIMENT 2 ==========")

run_1 = repository.start_run(
    user_id=USER_ID,

    thread_id=travel_thread.thread_id,

    agent_name="Travel Agent",

    user_query=(
        "Plan a three-day Bengaluru trip "
        "within 15000 INR."
    ),
)

print(run_1.model_dump_json(indent=2))

assert run_1.status == RunStatus.RUNNING

messages = repository.get_messages(
    USER_ID,
    travel_thread.thread_id,
)

print("Messages:", len(messages))

assert len(messages) == 1

print("\n========== EXPERIMENT 4 ==========")

completed_run = repository.complete_run(
    user_id=USER_ID,

    run_id=run_1.run_id,

    assistant_response=(
        "Your estimated trip cost is 14400 INR."
    ),

    llm_calls=3,

    tool_calls=5,

    total_tokens=4500,
)

print(
    completed_run.model_dump_json(
        indent=2
    )
)

assert completed_run.status == RunStatus.COMPLETED

messages = repository.get_messages(
    USER_ID,
    travel_thread.thread_id,
)

assert len(messages) == 2

assert messages[0].sequence_number == 1

assert messages[1].sequence_number == 2


print("\n========== EXPERIMENT 5 ==========")

run_2 = repository.start_run(
    user_id=USER_ID,
    thread_id=travel_thread.thread_id,
    agent_name="Travel Agent",
    user_query=(
        "Increase my budget to 20000 INR."
    ),
)

repository.complete_run(
    user_id=USER_ID,
    run_id=run_2.run_id,
    assistant_response=(
        "Your updated budget is 20000 INR."
    ),
    llm_calls=1,
    total_tokens=750,
)

messages = repository.get_messages(
    USER_ID,
    travel_thread.thread_id,
)

for message in messages:

    print(
        message.sequence_number,
        message.role.value,
        message.content,
    )

assert len(messages) == 4

assert run_1.run_id != run_2.run_id

assert run_1.thread_id == run_2.thread_id

# print("\n========== EXPERIMENT 6 ==========")

# python_thread = repository.create_thread(
#     user_id=USER_ID,
#     title="Python Learning",
# )

# aws_thread = repository.create_thread(
#     user_id=USER_ID,
#     title="AWS Architecture",
# )

# threads = repository.list_threads(
#     USER_ID
# )

# for thread in threads:

#     print(
#         thread.title,
#         thread.updated_at,
#     )

# assert len(threads) == 3

# print("\n========== EXPERIMENT 7 ==========")

# try:

#     repository.get_messages(
#         user_id=OTHER_USER_ID,
#         thread_id=travel_thread.thread_id,
#     )

# except ThreadNotFoundError as exc:

#     print("Expected error:", exc)

# else:

#     raise AssertionError(
#         "Unauthorized thread access was allowed."
#     )

# other_threads = repository.list_threads(
#     OTHER_USER_ID
# )

# assert len(other_threads) == 0

# print("\n========== EXPERIMENT 8 ==========")

# failed_run = repository.start_run(
#     user_id=USER_ID,
#     thread_id=travel_thread.thread_id,
#     agent_name="Travel Agent",
#     user_query="Find cheaper flights.",
# )

# failed_run = repository.fail_run(
#     user_id=USER_ID,
#     run_id=failed_run.run_id,
#     error="Provider unavailable: HTTP 503",
# )

# print(
#     failed_run.model_dump_json(
#         indent=2
#     )
# )

# assert failed_run.status == RunStatus.FAILED

# messages = repository.get_messages(
#     USER_ID,
#     travel_thread.thread_id,
# )

# print("Message count:", len(messages))

# assert len(messages) == 5

# print("\n========== EXPERIMENT 9 ==========")

# try:

#     repository.complete_run(
#         user_id=USER_ID,
#         run_id=run_1.run_id,
#         assistant_response="Duplicate response.",
#     )

# except InvalidRunTransitionError as exc:

#     print("Expected error:", exc)

# else:

#     raise AssertionError(
#         "Duplicate completion was allowed."
#     )


print("\n========== EXPERIMENT 10 ==========")

messages = repository.get_messages(
    user_id=USER_ID,
    thread_id=travel_thread.thread_id,
)

llm_messages = []

for message in messages:

    run = repository.get_run(
        USER_ID,
        message.run_id,
    )

    if run.status == RunStatus.COMPLETED:

        llm_messages.append(
            message.to_llm_message()
        )

for message in llm_messages:

    print(message)

assert len(llm_messages) == 4