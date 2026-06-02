"""RAG orchestration: retrieve context, generate a grounded cited answer."""

from __future__ import annotations

import logging

from enterprise_rag.config import Settings, get_settings
from enterprise_rag.generation import ClaudeGenerator
from enterprise_rag.models import Citation, RagAnswer, RetrievedChunk
from enterprise_rag.prompts import SYSTEM_PROMPT, build_user_message
from enterprise_rag.retrieval import Retriever

logger = logging.getLogger(__name__)

_NO_CONTEXT_ANSWER = (
    "I don't have enough information to answer that — no relevant context was found."
)


class RagService:
    """End-to-end question answering over the ingested corpus."""

    def __init__(
        self,
        settings: Settings | None = None,
        retriever: Retriever | None = None,
        generator: ClaudeGenerator | None = None,
    ):
        self._settings = settings or get_settings()
        self._retriever = retriever or Retriever(self._settings)
        self._generator = generator or ClaudeGenerator(self._settings)

    @staticmethod
    def _citations(contexts: list[RetrievedChunk]) -> list[Citation]:
        return [
            Citation(
                marker=i,
                source=c.source,
                chunk_index=c.chunk_index,
                score=c.score,
            )
            for i, c in enumerate(contexts, start=1)
        ]

    def answer(self, query: str, top_k: int | None = None) -> RagAnswer:
        """Answer ``query`` using retrieved context, with citations."""
        query = query.strip()
        if not query:
            raise ValueError("query must not be empty")

        contexts = self._retriever.retrieve(query, top_k=top_k)
        if not contexts:
            return RagAnswer(
                query=query,
                answer=_NO_CONTEXT_ANSWER,
                citations=[],
                contexts=[],
                model=self._generator.model,
            )

        user_message = build_user_message(query, contexts)
        text = self._generator.generate(SYSTEM_PROMPT, user_message)

        return RagAnswer(
            query=query,
            answer=text,
            citations=self._citations(contexts),
            contexts=contexts,
            model=self._generator.model,
        )
