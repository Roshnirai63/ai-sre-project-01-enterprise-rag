"""RAG orchestration and prompt/generation tests (fakes, no network)."""

import pytest

from enterprise_rag.config import Settings
from enterprise_rag.generation import ClaudeGenerator
from enterprise_rag.models import RetrievedChunk
from enterprise_rag.prompts import SYSTEM_PROMPT, build_user_message, format_context
from enterprise_rag.rag import RagService


def _ctx(n=2):
    return [
        RetrievedChunk(
            id=f"id{i}", score=0.9 - i * 0.1, source=f"s{i}.txt", chunk_index=i, text=f"passage {i}"
        )
        for i in range(n)
    ]


# --- prompts ---


def test_format_context_numbers_passages():
    rendered = format_context(_ctx(2))
    assert "[1]" in rendered and "[2]" in rendered
    assert "s0.txt" in rendered and "passage 1" in rendered


def test_build_user_message_with_and_without_context():
    msg = build_user_message("What is X?", _ctx(1))
    assert "Context passages:" in msg and "Question: What is X?" in msg

    empty = build_user_message("What is X?", [])
    assert "No context passages" in empty


# --- generation ---


class _TextBlock:
    type = "text"

    def __init__(self, text):
        self.text = text


class _Resp:
    def __init__(self, blocks):
        self.content = blocks


class FakeMessages:
    def __init__(self, text):
        self._text = text
        self.last_kwargs = None

    def create(self, **kwargs):
        self.last_kwargs = kwargs
        return _Resp([_TextBlock(self._text)])


class FakeAnthropic:
    def __init__(self, text):
        self.messages = FakeMessages(text)


def test_generator_concatenates_text_blocks():
    client = FakeAnthropic("The answer is 42 [1].")
    gen = ClaudeGenerator(settings=Settings(generation_model="claude-test"), client=client)
    out = gen.generate("sys", "user msg")
    assert out == "The answer is 42 [1]."
    assert client.messages.last_kwargs["model"] == "claude-test"
    assert client.messages.last_kwargs["system"] == "sys"


# --- orchestration ---


class FakeRetriever:
    def __init__(self, results):
        self._results = results

    def retrieve(self, query, top_k=None):
        return self._results


class FakeGenerator:
    model = "claude-test"

    def __init__(self, text="grounded answer [1]"):
        self._text = text
        self.called_with = None

    def generate(self, system, user_message):
        self.called_with = (system, user_message)
        return self._text


def test_answer_builds_citations_from_contexts():
    contexts = _ctx(2)
    gen = FakeGenerator()
    svc = RagService(settings=Settings(), retriever=FakeRetriever(contexts), generator=gen)

    result = svc.answer("What is X?")
    assert result.answer == "grounded answer [1]"
    assert len(result.citations) == 2
    assert result.citations[0].marker == 1
    assert result.citations[0].source == "s0.txt"
    assert result.model == "claude-test"
    # the system prompt was passed through
    assert gen.called_with[0] == SYSTEM_PROMPT


def test_answer_without_context_skips_generation():
    gen = FakeGenerator()
    svc = RagService(settings=Settings(), retriever=FakeRetriever([]), generator=gen)

    result = svc.answer("anything")
    assert result.citations == []
    assert result.contexts == []
    assert "don't have enough information" in result.answer
    assert gen.called_with is None  # generator not invoked


def test_answer_rejects_blank_query():
    svc = RagService(settings=Settings(), retriever=FakeRetriever([]), generator=FakeGenerator())
    with pytest.raises(ValueError):
        svc.answer("   ")
