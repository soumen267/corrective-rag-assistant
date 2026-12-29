"""Question text must never reach the console or the logs."""

import logging
import query_rewriter
import rag_graph
from conversation import ConversationHistory

from test_rag_graph import FakeLLM, pipeline  # noqa: F401  (fixture)

SECRET = "zebra-salary-4417"


def everything_written(capsys, caplog):
    captured = capsys.readouterr()
    return captured.out + captured.err + caplog.text


def test_a_question_that_retries_is_not_logged(pipeline, capsys, caplog):  # noqa: F811
    caplog.set_level(logging.DEBUG)
    # Nothing relevant the first time, so the corrective rewrite runs too.
    pipeline.grade_results = [[], pipeline.grade_results[0]]

    rag_graph.run_graph(f"What is {SECRET}?", ConversationHistory(), "alice")

    written = everything_written(capsys, caplog)
    assert pipeline.corrective_calls == 1
    assert "[CORRECTIVE REWRITE]" in written
    assert SECRET not in written


def test_the_query_rewriter_does_not_log_the_question(monkeypatch, capsys, caplog):
    caplog.set_level(logging.DEBUG)
    monkeypatch.setattr(
        query_rewriter, "get_fast_llm", lambda: FakeLLM(f"rewritten {SECRET}")
    )
    history = ConversationHistory()
    history.add_user_message("Earlier question")
    history.add_assistant_message("Earlier answer")

    query = query_rewriter.rewrite_query(f"And {SECRET}?", history)

    assert query == f"rewritten {SECRET}"
    assert SECRET not in everything_written(capsys, caplog)


def test_database_errors_hide_query_values():
    import database

    assert database.engine.hide_parameters is True
