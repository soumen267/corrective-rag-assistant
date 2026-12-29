"""The CI quality gate must fail on a low score and pass otherwise."""

from compare_retrieval import gate_failures

# 45 questions with two misses: Hit@3 and MRR are both 0.956.
RESULT = {"overall": {"count": 45, "hit1": 43, "hit3": 43, "rr": 43.0}}


def test_scores_at_or_above_the_minimum_pass():
    assert gate_failures(RESULT, 0.95, 0.95) == []
    assert gate_failures(RESULT, 43 / 45, 43 / 45) == []


def test_each_low_score_is_reported():
    assert gate_failures(RESULT, 0.97, 0.98) == [
        "Hit@3 0.956 is below 0.970",
        "MRR 0.956 is below 0.980",
    ]


def test_no_minimum_means_no_gate():
    assert gate_failures(RESULT, None, None) == []


def test_an_empty_question_set_fails():
    empty = {"overall": {"count": 0, "hit1": 0, "hit3": 0, "rr": 0.0}}

    assert len(gate_failures(empty, 0.95, 0.95)) == 2
