"""Two-model setup: helper steps on the fast model, answers escalate when weak."""

from types import SimpleNamespace

import pytest

import llm
import rag_graph
from conversation import ConversationHistory
from test_rag_graph import FakeLLM, make_result


# --- model selection --------------------------------------------------------


@pytest.fixture()
def clean_env(monkeypatch):
    for name in (
        "LLM_PROVIDER", "OLLAMA_MODEL", "OLLAMA_FAST_MODEL", "OLLAMA_LARGE_MODEL",
        "BEDROCK_MODEL_ID", "BEDROCK_FAST_MODEL_ID", "BEDROCK_LARGE_MODEL_ID",
        "LLM_CASCADE",
    ):
        monkeypatch.delenv(name, raising=False)


def test_nothing_changes_without_the_new_settings(clean_env):
    assert llm._model_names() == ("llama3.2", "llama3.2")
    assert llm.cascade_active() is False
    assert llm.get_model_id() == "ollama:llama3.2"


def test_fast_and_large_models_are_resolved(clean_env, monkeypatch):
    monkeypatch.setenv("OLLAMA_FAST_MODEL", "llama3.2")
    monkeypatch.setenv("OLLAMA_LARGE_MODEL", "qwen2.5:7b")

    assert llm.get_fast_llm().model == "llama3.2"
    assert llm.get_llm().model == "qwen2.5:7b"
    assert llm.cascade_active() is True
    assert llm.get_model_id() == "ollama:llama3.2>qwen2.5:7b"


def test_cascade_can_be_switched_off(clean_env, monkeypatch):
    monkeypatch.setenv("OLLAMA_FAST_MODEL", "llama3.2")
    monkeypatch.setenv("OLLAMA_LARGE_MODEL", "qwen2.5:7b")
    monkeypatch.setenv("LLM_CASCADE", "off")

    assert llm.cascade_active() is False


def test_bedrock_models_are_resolved(clean_env, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "bedrock")
    monkeypatch.setenv("BEDROCK_MODEL_ID", "base")
    monkeypatch.setenv("BEDROCK_LARGE_MODEL_ID", "big")

    assert llm._model_names() == ("base", "big")


# --- graph behaviour --------------------------------------------------------


@pytest.fixture()
def cascade(monkeypatch, clean_env):
    monkeypatch.setenv("OLLAMA_FAST_MODEL", "small")
    monkeypatch.setenv("OLLAMA_LARGE_MODEL", "big")
    monkeypatch.delenv("RAG_GROUNDEDNESS_CHECK", raising=False)
    monkeypatch.delenv("RAG_BLOCK_UNGROUNDED", raising=False)

    state = SimpleNamespace(
        fast=FakeLLM(reply="Fast answer [Source 1]."),
        large=FakeLLM(reply="Large answer [Source 1]."),
        verdicts=[],  # groundedness results, consumed in order
    )
    monkeypatch.setattr(rag_graph, "get_fast_llm", lambda: state.fast)
    monkeypatch.setattr(rag_graph, "get_llm", lambda: state.large)
    monkeypatch.setattr(rag_graph, "rewrite_query", lambda question, history: question)
    monkeypatch.setattr(rag_graph, "retrieve_documents", lambda query, owner_id, widen=False: [make_result()])
    monkeypatch.setattr(rag_graph, "grade_documents", lambda question, search_results: search_results)
    monkeypatch.setattr(
        rag_graph, "check_groundedness", lambda answer, documents: state.verdicts.pop(0)
    )
    return state


def run():
    return rag_graph.run_graph("How does middleware work?", ConversationHistory(), "alice")


def test_good_fast_answer_does_not_escalate(cascade):
    cascade.verdicts = [True]

    result = run()

    assert result.answer == "Fast answer [Source 1]."
    assert len(cascade.fast.calls) == 1 and cascade.large.calls == []


def test_ungrounded_fast_answer_escalates_once(cascade):
    cascade.verdicts = [False, True]

    result = run()

    assert result.answer == "Large answer [Source 1]."
    assert result.grounded is True
    assert len(cascade.fast.calls) == 1 and len(cascade.large.calls) == 1


def test_abstention_with_relevant_documents_escalates(cascade):
    cascade.fast.reply = rag_graph.FALLBACK_ANSWER
    cascade.verdicts = [True, True]

    result = run()

    assert result.answer == "Large answer [Source 1]."
    assert len(cascade.large.calls) == 1


def test_escalation_happens_at_most_once(cascade):
    cascade.verdicts = [False, False]

    result = run()

    assert len(cascade.fast.calls) == 1 and len(cascade.large.calls) == 1
    assert result.grounded is False  # still flagged, never loops


def test_blocking_applies_only_after_the_large_model_failed(cascade, monkeypatch):
    monkeypatch.setenv("RAG_BLOCK_UNGROUNDED", "1")
    cascade.verdicts = [False, False]

    result = run()

    assert result.answer == rag_graph.FALLBACK_ANSWER
    assert len(cascade.large.calls) == 1  # it got its chance first


def test_without_a_cascade_answers_use_the_main_model(cascade, monkeypatch):
    monkeypatch.setenv("LLM_CASCADE", "off")
    cascade.verdicts = [False]

    result = run()

    assert result.answer == "Large answer [Source 1]."
    assert cascade.fast.calls == []
