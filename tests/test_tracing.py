"""Optional tracing counts model calls and tokens, and records no text."""

import logging

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

import document_grader
import rag_graph
from conversation import ConversationHistory

from test_rag_graph import make_result, pipeline  # noqa: F401  (fixture)

SECRET = "zebra-salary-4417"


class CountingModel(BaseChatModel):
    """A chat model that reports fixed token counts."""

    reply: str
    report_usage: bool = True

    @property
    def _llm_type(self) -> str:
        return "counting"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        usage = {"input_tokens": 100, "output_tokens": 7, "total_tokens": 107}
        message = AIMessage(
            content=self.reply, usage_metadata=usage if self.report_usage else None
        )
        return ChatResult(generations=[ChatGeneration(message=message)])


@pytest.fixture()
def graded_pipeline(pipeline, monkeypatch):  # noqa: F811
    """Real grading (three parallel calls) followed by one answer call."""
    pipeline.retrieve_results = [[make_result(f"c{n}") for n in range(3)]]
    pipeline.llm = CountingModel(reply=f"The {SECRET} is monthly [Source 1].")
    monkeypatch.setattr(rag_graph, "grade_documents", document_grader.grade_documents)
    monkeypatch.setattr(
        document_grader, "get_fast_llm", lambda: CountingModel(reply="relevant")
    )
    monkeypatch.delenv("GRADER_SKIP_SCORE", raising=False)
    monkeypatch.delenv("GRADER_REJECT_SCORE", raising=False)
    return pipeline


def ask(caplog):
    caplog.set_level(logging.DEBUG)
    rag_graph.run_graph(f"When is {SECRET} paid?", ConversationHistory(), "alice")
    return [r.getMessage() for r in caplog.records if "[TRACE]" in r.getMessage()]


def test_tracing_is_off_by_default(graded_pipeline, monkeypatch, caplog):
    monkeypatch.delenv("RAG_TRACING", raising=False)

    assert ask(caplog) == []


def test_calls_and_tokens_are_counted_per_node(graded_pipeline, monkeypatch, caplog):
    monkeypatch.setenv("RAG_TRACING", "on")

    grading, answer, total = ask(caplog)

    assert "node=grade_documents calls=3 input_tokens=300 output_tokens=21" in grading
    assert "node=generate calls=1 input_tokens=100 output_tokens=7" in answer
    assert "llm_calls=4 input_tokens=400 output_tokens=28" in total
    assert "failed=0 without_usage=0" in total
    assert all(SECRET not in line for line in (grading, answer, total))


def test_missing_token_counts_are_reported(graded_pipeline, monkeypatch, caplog):
    monkeypatch.setenv("RAG_TRACING", "on")
    graded_pipeline.llm = CountingModel(reply="Monthly.", report_usage=False)

    assert "llm_calls=4 input_tokens=300" in ask(caplog)[-1]
    assert "without_usage=1" in ask(caplog)[-1]


def test_a_failed_question_is_still_traced(graded_pipeline, monkeypatch, caplog):
    monkeypatch.setenv("RAG_TRACING", "on")

    def broken(answer, documents):
        raise RuntimeError("judge unavailable")

    monkeypatch.setattr(rag_graph, "check_groundedness", broken)

    with pytest.raises(RuntimeError):
        ask(caplog)

    assert "llm_calls=4" in caplog.text
