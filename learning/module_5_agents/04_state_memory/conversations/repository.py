from abc import ABC, abstractmethod

from .models import (
    ConversationThread,
    ConversationMessage,
    AgentRun,
)

class ConversationRepository(ABC):

    @abstractmethod
    def create_thread(
        self,
        user_id: str,
        title: str,
    ) -> ConversationThread:
        pass

    @abstractmethod
    def get_thread(
        self,
        user_id: str,
        thread_id: str,
    ) -> ConversationThread:
        pass

    @abstractmethod
    def list_threads(
        self,
        user_id: str,
    ) -> list[ConversationThread]:
        pass

    @abstractmethod
    def start_run(
        self,
        user_id: str,
        thread_id: str,
        agent_name: str,
        user_query: str,
    ) -> AgentRun:
        pass

    @abstractmethod
    def get_run(
        self,
        user_id: str,
        run_id: str,
    ) -> AgentRun:
        pass

    @abstractmethod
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
        pass

    @abstractmethod
    def fail_run(
        self,
        user_id: str,
        run_id: str,
        error: str,
    ) -> AgentRun:
        pass

    @abstractmethod
    def get_messages(
        self,
        user_id: str,
        thread_id: str,
    ) -> list[ConversationMessage]:
        pass