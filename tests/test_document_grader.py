from langchain_core.documents import Document

import document_grader


def _results(*scores):
    return [(Document(page_content=f"chunk {i}"), s) for i, s in enumerate(scores)]


def _count_calls(monkeypatch, verdict=True):
    calls = []

    def fake(question, document):
        calls.append(document.page_content)
        return verdict

    monkeypatch.setattr(document_grader, "grade_document", fake)
    return calls


def test_default_grades_every_chunk(monkeypatch):
    monkeypatch.delenv("GRADER_SKIP_SCORE", raising=False)
    monkeypatch.delenv("GRADER_REJECT_SCORE", raising=False)
    calls = _count_calls(monkeypatch)
    out = document_grader.grade_documents("q", _results(9, 5, -9))
    assert len(calls) == 3 and len(out) == 3


def test_thresholds_skip_llm_and_keep_order(monkeypatch):
    monkeypatch.setenv("GRADER_SKIP_SCORE", "5")
    monkeypatch.setenv("GRADER_REJECT_SCORE", "-5")
    calls = _count_calls(monkeypatch, verdict=False)
    out = document_grader.grade_documents("q", _results(9, 2, -9))
    assert calls == ["chunk 1"]  # only the uncertain chunk is graded
    assert [d.page_content for d, _ in out] == ["chunk 0"]


def test_all_rejected_makes_no_llm_call(monkeypatch):
    monkeypatch.setenv("GRADER_REJECT_SCORE", "-5")
    calls = _count_calls(monkeypatch)
    assert document_grader.grade_documents("q", _results(-8, -9)) == []
    assert calls == []


def test_empty_and_bad_threshold(monkeypatch):
    monkeypatch.setenv("GRADER_SKIP_SCORE", "abc")
    assert document_grader.grade_documents("q", []) == []
    calls = _count_calls(monkeypatch)
    document_grader.grade_documents("q", _results(9))
    assert len(calls) == 1


def test_verdict_log_shows_reranker_score(monkeypatch, caplog):
    caplog.set_level("INFO", logger="document_grader")
    monkeypatch.delenv("GRADER_SKIP_SCORE", raising=False)
    monkeypatch.delenv("GRADER_REJECT_SCORE", raising=False)
    _count_calls(monkeypatch, verdict=False)
    document_grader.grade_documents("q", _results(-0.4))
    assert "NOT RELEVANT score=-0.40" in caplog.text
