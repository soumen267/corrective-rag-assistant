"""Verdict parsing and the abstention shortcut for the grader and the judge."""

import pytest

import document_grader
import groundedness
from test_rag_graph import FakeLLM, make_result


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("relevant", True),
        ("Relevant.", True),
        ("  RELEVANT\n", True),
        ("relevant, because it names the setting", True),
        ("not_relevant", False),
        ("not relevant", False),
        ("Not_relevant.", False),
        ("irrelevant", False),
        ("", False),
    ],
)
def test_grader_verdict_parsing(reply, expected):
    assert document_grader.parse_relevance(reply) is expected


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("yes", True),
        ("Yes.", True),
        ("Yes, it does", True),
        ("yes, the source says so", True),
        ("no", False),
        ("No, it adds a fact", False),
        ("yes, but not the second step", False),  # hedged
        ("yes however the number differs", False),  # hedged
        ("grounded", False),
        ("", False),
    ],
)
def test_judge_verdict_parsing(reply, expected):
    assert groundedness.parse_yes_no(reply, "yes") is expected


@pytest.mark.parametrize(
    "answer",
    [
        "I don't have enough information in the provided documents.",
        "I don’t have enough information in the provided documents [Source 1].",
        "I do not have enough information in the provided documents",
    ],
)
def test_exact_decline_is_an_abstention(answer):
    assert groundedness.is_abstention(answer) is True


def test_a_decline_phrase_tacked_on_to_a_real_answer_is_still_checked(monkeypatch):
    llm = FakeLLM(reply="no")
    monkeypatch.setattr(groundedness, "get_fast_llm", lambda: llm)
    document, _ = make_result()

    answer = (
        "Middleware runs on a quantum cluster [Source 1]. "
        "I don't have enough information in the provided documents."
    )

    assert groundedness.is_abstention(answer) is False
    assert groundedness.check_groundedness(answer, [document]) is False
    assert len(llm.calls) == 1  # the judge was asked, not skipped
