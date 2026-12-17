"""Audit log: events are written, never contain question text, never break a request."""

from hashlib import sha256

from sqlalchemy import select

import api
import audit


def _rows(factory):
    with factory() as db:
        return list(db.scalars(select(audit.AuditLog).order_by(audit.AuditLog.id)))


def test_login_success_and_failure_are_logged(
    client, make_user, sqlite_session_factory
):
    _user, password = make_user("alice")
    client.post("/auth/login", json={"username": "alice", "password": "wrong-password"})
    client.post("/auth/login", json={"username": "alice", "password": password})

    actions = [(r.action, r.username) for r in _rows(sqlite_session_factory)]
    assert actions == [("login_failed", "alice"), ("login_success", "alice")]


def test_chat_logs_hash_and_model_but_not_question_text(
    client, auth_headers, monkeypatch, sqlite_session_factory
):
    from rag_graph import RAGAnswer

    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_MODEL", "llama3.2")
    monkeypatch.setattr(api, "run_graph", lambda **_: RAGAnswer("A", [], True))
    headers = auth_headers("alice")

    question = "What is my secret project code?"
    assert client.post("/chat", headers=headers, json={"question": question}).status_code == 200

    row = [r for r in _rows(sqlite_session_factory) if r.action == "chat"][0]
    assert row.username == "alice"
    assert row.model_id == "ollama:llama3.2"
    assert row.question_hash == sha256(question.encode()).hexdigest()
    assert question not in (row.detail or "")


def test_document_upload_and_delete_are_logged(
    client, auth_headers, monkeypatch, sqlite_session_factory
):
    monkeypatch.setattr(api, "index_file", lambda *a, **k: 2)
    monkeypatch.setattr(api, "delete_file_from_index", lambda *a, **k: None)
    headers = auth_headers("alice")

    up = client.post("/documents", headers=headers, files={"file": ("n.txt", b"hello world")})
    assert up.status_code == 200, up.text
    client.delete("/documents", headers=headers, params={"source": up.json()["source"]})

    actions = [r.action for r in _rows(sqlite_session_factory)]
    assert "document_upload" in actions and "document_delete" in actions


def test_audit_failure_never_raises(monkeypatch):
    def broken():
        raise RuntimeError("database down")

    monkeypatch.setattr(audit, "SessionLocal", broken)
    audit.record_event("chat", "alice", question="q")  # must not raise
