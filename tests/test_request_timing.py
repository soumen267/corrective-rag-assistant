"""Request ID header, [REQUEST] timing log, and latency in the chat audit row."""

import logging
import re

from sqlalchemy import select

import api
import audit


def test_response_has_request_id_header(client):
    response = client.get("/health")
    assert re.fullmatch(r"[0-9a-f]{12}", response.headers["X-Request-ID"])


def test_request_is_logged_with_id_and_seconds(client, caplog):
    with caplog.at_level(logging.INFO, logger="api"):
        response = client.get("/health")

    line = next(r.getMessage() for r in caplog.records if "[REQUEST]" in r.getMessage())
    assert f"id={response.headers['X-Request-ID']}" in line
    assert "path=/health" in line and "status=200" in line
    assert re.search(r"seconds=\d+\.\d{2}", line)


def test_chat_audit_row_has_seconds_and_request_id_but_no_question(
    client, auth_headers, monkeypatch, sqlite_session_factory
):
    from rag_graph import RAGAnswer

    monkeypatch.setattr(api, "run_graph", lambda **_: RAGAnswer("A", [], True))
    question = "What is my secret project code?"
    response = client.post(
        "/chat", headers=auth_headers("alice"), json={"question": question}
    )
    assert response.status_code == 200

    with sqlite_session_factory() as db:
        row = [
            r for r in db.scalars(select(audit.AuditLog)) if r.action == "chat"
        ][0]
    assert re.search(r"seconds=\d+\.\d{2}", row.detail)
    assert f"request_id={response.headers['X-Request-ID']}" in row.detail
    assert question not in row.detail
