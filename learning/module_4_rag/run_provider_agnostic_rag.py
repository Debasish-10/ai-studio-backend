
from dataclasses import dataclass
from typing import Protocol


# -------------------------------------
# 1. Data contracts
# -------------------------------------

@dataclass(frozen=True)
class Evidence:
    source_id: str
    text: str


@dataclass(frozen=True)
class RAGResponse:
    answer: str
    source_ids: list[str]


# -------------------------------------
# 2. Service contracts
# -------------------------------------

class Retriever(Protocol):
    def retrieve(
        self,
        question: str,
        authorized_source_ids: set[str],
    ) -> list[Evidence]:
        ...


class Generator(Protocol):
    def generate(
        self,
        question: str,
        context: str,
    ) -> str:
        ...


# -------------------------------------
# 3. Fake retrieval implementation
# -------------------------------------

class FakeRetriever:
    def retrieve(
        self,
        question: str,
        authorized_source_ids: set[str],
    ) -> list[Evidence]:

        documents = [
            Evidence(
                source_id="D1",
                text=(
                    "Employees can carry forward "
                    "10 unused leave days."
                ),
            ),
            Evidence(
                source_id="D2",
                text=(
                    "Carry-forward requires "
                    "manager approval."
                ),
            ),
        ]

        # Demonstration of an already trusted scope.
        return [
            document
            for document in documents
            if document.source_id in authorized_source_ids
        ]


# -------------------------------------
# 4. Fake LLM implementations
# -------------------------------------

class FakeGroqGenerator:
    def generate(self, question, context):
        return f"[Groq Simulation]\n{context}"


class FakeGeminiGenerator:
    def generate(self, question, context):
        return f"[Gemini Simulation]\n{context}"


# -------------------------------------
# 5. Context builder
# -------------------------------------

class ContextBuilder:
    def build(self, evidence: list[Evidence]) -> str:
        return "\n".join(
            f"[{item.source_id}] {item.text}"
            for item in evidence
        )


# -------------------------------------
# 6. RAG Orchestrator
# -------------------------------------

class RAGService:
    def __init__(
        self,
        retriever: Retriever,
        generator: Generator,
        context_builder: ContextBuilder,
    ):
        self.retriever = retriever
        self.generator = generator
        self.context_builder = context_builder

    def answer(
        self,
        question: str,
        authorized_source_ids: set[str],
    ) -> RAGResponse:

        evidence = self.retriever.retrieve(
            question,
            authorized_source_ids,
        )

        if not evidence:
            return RAGResponse(
                answer="Insufficient evidence.",
                source_ids=[],
            )

        context = self.context_builder.build(evidence)

        answer = self.generator.generate(
            question,
            context,
        )

        return RAGResponse(
            answer=answer,
            source_ids=[
                item.source_id
                for item in evidence
            ],
        )


# -------------------------------------
# 7. Dependency injection
# -------------------------------------

def main():
    retriever = FakeRetriever()
    context_builder = ContextBuilder()

    question = (
        "What is the leave carry-forward policy?"
    )

    authorized_sources = {"D1", "D2"}

    for generator in [
        FakeGroqGenerator(),
        FakeGeminiGenerator(),
    ]:
        rag = RAGService(
            retriever=retriever,
            generator=generator,
            context_builder=context_builder,
        )

        result = rag.answer(
            question,
            authorized_sources,
        )

        print("\n", result.answer)
        print("Sources:", result.source_ids)


if __name__ == "__main__":
    main()
