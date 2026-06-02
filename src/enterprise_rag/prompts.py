"""Prompt construction for grounded, cited generation."""

from __future__ import annotations

from enterprise_rag.models import RetrievedChunk

SYSTEM_PROMPT = (
    "You are an enterprise knowledge assistant. Answer the user's question "
    "using ONLY the numbered context passages provided. Cite the passages you "
    "use with inline markers like [1], [2]. If the context does not contain "
    "the answer, say you don't have enough information — do not invent facts."
)


def format_context(contexts: list[RetrievedChunk]) -> str:
    """Render retrieved chunks as a numbered context block."""
    blocks = []
    for i, chunk in enumerate(contexts, start=1):
        blocks.append(f"[{i}] (source: {chunk.source})\n{chunk.text}")
    return "\n\n".join(blocks)


def build_user_message(query: str, contexts: list[RetrievedChunk]) -> str:
    """Build the user turn: context block followed by the question."""
    if not contexts:
        return f"Question: {query}\n\n(No context passages were retrieved.)"
    return f"Context passages:\n\n{format_context(contexts)}\n\nQuestion: {query}"
