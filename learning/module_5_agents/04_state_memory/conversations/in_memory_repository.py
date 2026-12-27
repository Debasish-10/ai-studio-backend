from threading import RLock

from .repository import ConversationRepository

from .models import (
    ConversationThread,
    ConversationMessage,
    AgentRun,
    MessageRole,
    RunStatus,
    utc_now,
)

from .exceptions import (
    ThreadNotFoundError,
    RunNotFoundError,
    InvalidRunTransitionError,
    ActiveRunError,
)


class InMemoryConversationRepository(
    ConversationRepository
):

    def __init__(self):

        self._threads: dict[
            str,
            ConversationThread
        ] = {}

        self._runs: dict[
            str,
            AgentRun
        ] = {}

        self._messages: dict[
            str,
            list[ConversationMessage]
        ] = {}

        self._lock = RLock()

    def create_thread(
        self,
        user_id: str,
        title: str,
    ) -> ConversationThread:

        thread = ConversationThread(
            user_id=user_id,
            title=title,
        )

        with self._lock:

            self._threads[thread.thread_id] = thread

            self._messages[thread.thread_id] = []

        return thread.model_copy(deep=True)


    def _require_thread(
        self,
        user_id: str,
        thread_id: str,
    ) -> ConversationThread:

        thread = self._threads.get(thread_id)

        if thread is None or thread.user_id != user_id:

            raise ThreadNotFoundError(
                "Conversation thread not found."
            )

        return thread


    def get_thread(
        self,
        user_id: str,
        thread_id: str,
    ) -> ConversationThread:

        with self._lock:

            thread = self._require_thread(
                user_id,
                thread_id,
            )

            return thread.model_copy(deep=True)


    def list_threads(
        self,
        user_id: str,
    ) -> list[ConversationThread]:

        with self._lock:

            threads = [
                thread.model_copy(deep=True)
                for thread in self._threads.values()
                if thread.user_id == user_id
            ]

            return sorted(
                threads,
                key=lambda thread: (
                    thread.updated_at,
                    thread.thread_id,
                ),
                reverse=True,
            )


    def start_run(
        self,
        user_id: str,
        thread_id: str,
        agent_name: str,
        user_query: str,
    ) -> AgentRun:

        with self._lock:

            thread = self._require_thread(
                user_id,
                thread_id,
            )

            active_run = any(
                run.thread_id == thread_id
                and run.status in {
                    RunStatus.PENDING,
                    RunStatus.RUNNING,
                }
                for run in self._runs.values()
            )

            if active_run:

                raise ActiveRunError(
                    "This thread already has an active run."
                )

            run = AgentRun(
                thread_id=thread_id,
                user_id=user_id,
                agent_name=agent_name,
            )

            run.status = RunStatus.RUNNING

            run.started_at = utc_now()

            messages = self._messages[thread_id]

            message = ConversationMessage(
                thread_id=thread_id,
                run_id=run.run_id,
                role=MessageRole.USER,
                content=user_query,
                sequence_number=len(messages) + 1,
            )

            self._runs[run.run_id] = run

            messages.append(message)

            thread.updated_at = utc_now()

            return run.model_copy(deep=True)


    def _require_run(
        self,
        user_id: str,
        run_id: str,
    ) -> AgentRun:

        run = self._runs.get(run_id)

        if run is None or run.user_id != user_id:

            raise RunNotFoundError(
                "Agent run not found."
            )

        return run


    def get_run(
        self,
        user_id: str,
        run_id: str,
    ) -> AgentRun:

        with self._lock:

            run = self._require_run(
                user_id,
                run_id,
            )

            return run.model_copy(deep=True)

    def complete_run(
        self,
        user_id: str,
        run_id: str,
        assistant_response: str,
        *,
        llm_calls: int = 0,
        tool_calls: int = 0,
        total_tokens: int = 0,
        estimated_cost_usd: float | None = None,
    ) -> AgentRun:

        with self._lock:

            run = self._require_run(
                user_id,
                run_id,
            )

            if run.status != RunStatus.RUNNING:

                raise InvalidRunTransitionError(
                    "Only a running execution can complete."
                )

            thread = self._require_thread(
                user_id,
                run.thread_id,
            )

            messages = self._messages[run.thread_id]

            message = ConversationMessage(
                thread_id=run.thread_id,
                run_id=run_id,
                role=MessageRole.ASSISTANT,
                content=assistant_response,
                sequence_number=len(messages) + 1,
            )

            completed_run = AgentRun.model_validate({
                **run.model_dump(),

                "status": RunStatus.COMPLETED,

                "llm_calls": llm_calls,

                "tool_calls": tool_calls,

                "total_tokens": total_tokens,

                "estimated_cost_usd": estimated_cost_usd,

                "completed_at": utc_now(),
            })

            self._runs[run_id] = completed_run

            messages.append(message)

            thread.updated_at = utc_now()

            return completed_run.model_copy(
                deep=True
            )

    def fail_run(
        self,
        user_id: str,
        run_id: str,
        error: str,
    ) -> AgentRun:

        with self._lock:

            run = self._require_run(
                user_id,
                run_id,
            )

            if run.status != RunStatus.RUNNING:

                raise InvalidRunTransitionError(
                    "Only a running execution can fail."
                )

            run.status = RunStatus.FAILED

            run.error = error

            run.completed_at = utc_now()

            self._threads[
                run.thread_id
            ].updated_at = utc_now()

            return run.model_copy(deep=True)


    def get_messages(
        self,
        user_id: str,
        thread_id: str,
    ) -> list[ConversationMessage]:

        with self._lock:

            self._require_thread(
                user_id,
                thread_id,
            )

            return [
                message.model_copy(deep=True)
                for message in self._messages[thread_id]
            ]