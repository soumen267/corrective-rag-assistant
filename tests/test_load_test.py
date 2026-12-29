"""The load test's fake model must keep passing the app's real reply parsers."""

from langchain_core.documents import Document

import document_grader
import groundedness
from load_test import FakeLLM, percentile


def test_fake_model_passes_grading_and_groundedness(monkeypatch):
    fake = FakeLLM(delay=0)
    monkeypatch.setattr(document_grader, "get_fast_llm", lambda: fake)
    monkeypatch.setattr(groundedness, "get_fast_llm", lambda: fake)
    document = Document(page_content="Invoices are paid monthly.")

    assert document_grader.grade_document("When are invoices paid?", document)
    assert groundedness.check_groundedness("Monthly.", [document])
    assert fake.calls == {"grade": 1, "groundedness": 1}


def test_percentile_uses_nearest_rank():
    values = [float(number) for number in range(1, 21)]

    assert percentile(values, 0.50) == 10.0
    assert percentile(values, 0.95) == 19.0
    assert percentile([], 0.95) == 0.0
