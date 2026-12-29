"""Structured verdicts are optional and fall back to the one-word reply."""

from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

import document_grader
import groundedness
from verdicts import FORMAT_NOTE, GroundednessVerdict, RelevanceVerdict

DOCUMENT = Document(page_content="Invoices are paid monthly.")


class FakeModel:
    """Gives one structured result and one text reply, and records the calls."""

    def __init__(self, parsed=None, text="relevant", error=None):
        self.parsed, self.text, self.error = parsed, text, error
        self.schemas, self.structured_messages, self.text_calls = [], [], 0

    def with_structured_output(self, schema, include_raw):
        assert include_raw
        self.schemas.append(schema)
        return SimpleNamespace(invoke=self._structured)

    def _structured(self, messages):
        self.structured_messages = messages
        if self.error:
            raise self.error
        return {"parsed": self.parsed, "raw": None, "parsing_error": None}

    def invoke(self, messages):
        self.text_calls += 1
        return SimpleNamespace(content=self.text)


def use(monkeypatch, model, setting="on"):
    monkeypatch.setenv("RAG_STRUCTURED_VERDICTS", setting)
    monkeypatch.setattr(document_grader, "get_fast_llm", lambda: model)
    monkeypatch.setattr(groundedness, "get_fast_llm", lambda: model)
    return model


def test_off_by_default_uses_only_the_text_reply(monkeypatch):
    model = use(monkeypatch, FakeModel())
    monkeypatch.delenv("RAG_STRUCTURED_VERDICTS")

    assert document_grader.grade_document("When?", DOCUMENT)
    assert model.schemas == []
    assert model.text_calls == 1


@pytest.mark.parametrize("verdict", [True, False])
def test_the_grader_uses_the_structured_verdict(monkeypatch, verdict):
    model = use(monkeypatch, FakeModel(parsed=RelevanceVerdict(relevant=verdict)))

    assert document_grader.grade_document("When?", DOCUMENT) is verdict
    assert model.schemas == [RelevanceVerdict]
    assert model.structured_messages[-1].content == FORMAT_NOTE
    assert model.text_calls == 0


@pytest.mark.parametrize("verdict", [True, False])
def test_groundedness_uses_the_structured_verdict(monkeypatch, verdict):
    model = use(monkeypatch, FakeModel(parsed=GroundednessVerdict(supported=verdict)))

    assert groundedness.check_groundedness("Monthly.", [DOCUMENT]) is verdict
    assert model.schemas == [GroundednessVerdict]
    assert model.text_calls == 0


@pytest.mark.parametrize(
    "broken", [{"parsed": None}, {"error": ValueError("zebra-salary-4417")}]
)
def test_a_bad_structured_reply_falls_back_to_text(monkeypatch, caplog, broken):
    model = use(monkeypatch, FakeModel(text="yes", **broken))

    assert groundedness.check_groundedness("Monthly.", [DOCUMENT])
    assert model.text_calls == 1
    assert "Using the text reply" in caplog.text
    assert "zebra-salary-4417" not in caplog.text
