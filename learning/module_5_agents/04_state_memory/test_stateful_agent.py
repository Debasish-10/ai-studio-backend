from dotenv import load_dotenv

from agent_core.providers.factory import (
    create_provider,
)

from .agents.stateless_agent import StatelessAgent

from .agents.stateful_agent import StatefulAgent

from .memory.in_memory_store import (
    InMemoryConversationStore,
)


load_dotenv()


provider = create_provider()

memory_store = InMemoryConversationStore()


stateless_agent = StatelessAgent(
    provider=provider,
)

stateful_agent = StatefulAgent(
    provider=provider,
    memory_store=memory_store,
)

print("\n========== EXPERIMENT 9 ==========")

shared_store = InMemoryConversationStore()

gemini_agent = StatefulAgent(
    provider=create_provider("gemini"),
    memory_store=shared_store,
)

groq_agent = StatefulAgent(
    provider=create_provider("groq"),
    memory_store=shared_store,
)

response_1 = gemini_agent.run(
    user_query=(
        "My project is called AI Studio. "
        "Its backend uses FastAPI and "
        "its frontend uses React."
    ),
    user_id="user_101",
    thread_id="project_001",
)

print("Gemini:", response_1)

response_2 = groq_agent.run(
    user_query=(
        "What is my project called and "
        "which frontend and backend technologies "
        "am I using?"
    ),
    user_id="user_101",
    thread_id="project_001",
)

print("Groq:", response_2)