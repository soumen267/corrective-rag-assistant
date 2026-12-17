"""Answer feedback and "delete all my data"."""

from sqlalchemy import select

import api
import audit
import chat_models
import document_models
import feedback_models
from rag_graph import RAGAnswer


def _chat(client, headers, monkeypatch, question="Q?"):
    monkeypatch.setattr(api, "run_graph", lambda **_: RAGAnswer("A", [], True))
    response = client.post("/chat", headers=headers, json={"question": question})
    assert response.status_code == 200, response.text
    return response.json()


def test_chat_returns_the_assistant_message_id(client, auth_headers, monkeypatch, sqlite_session_factory):
    body = _chat(client, auth_headers("alice"), monkeypatch)

    with sqlite_session_factory() as db:
        message = db.get(chat_models.ChatMessage, body["message_id"])
    assert message.role == "assistant"


def test_feedback_saved_and_updated_not_duplicated(client, auth_headers, monkeypatch, sqlite_session_factory):
    headers = auth_headers("alice")
    message_id = _chat(client, headers, monkeypatch)["message_id"]

    assert client.post("/feedback", headers=headers, json={"message_id": message_id, "rating": "up"}).status_code == 200
    client.post("/feedback", headers=headers, json={"message_id": message_id, "rating": "down", "comment": "wrong"})

    with sqlite_session_factory() as db:
        rows = list(db.scalars(select(feedback_models.AnswerFeedback)))
    assert len(rows) == 1 and rows[0].rating == "down" and rows[0].comment == "wrong"


def test_feedback_rejects_bad_rating_and_foreign_message(client, auth_headers, make_user, monkeypatch):
    alice = auth_headers("alice")
    message_id = _chat(client, alice, monkeypatch)["message_id"]

    bad = client.post("/feedback", headers=alice, json={"message_id": message_id, "rating": "meh"})
    assert bad.status_code == 422

    mallory = auth_headers("mallory")
    foreign = client.post("/feedback", headers=mallory, json={"message_id": message_id, "rating": "up"})
    missing = client.post("/feedback", headers=mallory, json={"message_id": 99999, "rating": "up"})
    assert foreign.status_code == missing.status_code == 404
    assert foreign.json() == missing.json()


def test_delete_my_data_requires_confirmation(client, auth_headers):
    assert client.delete("/account/data", headers=auth_headers("alice")).status_code == 400


def test_delete_my_data_removes_only_the_callers_data(
    client, auth_headers, monkeypatch, sqlite_session_factory, tmp_path
):
    deleted_filters = []

    class FakeStore:
        def delete(self, where):
            deleted_filters.append(where)

    monkeypatch.setattr(api, "get_vector_store", lambda: FakeStore())
    monkeypatch.setattr(api, "index_file", lambda *a, **k: 1)

    alice = auth_headers("alice")
    bob = auth_headers("bob")
    for headers in (alice, bob):
        _chat(client, headers, monkeypatch)
        client.post("/documents", headers=headers, files={"file": ("n.txt", b"hello world")})
    message_id = _chat(client, alice, monkeypatch)["message_id"]
    client.post("/feedback", headers=alice, json={"message_id": message_id, "rating": "up"})

    response = client.delete("/account/data", params={"confirm": "true"}, headers=alice)
    assert response.status_code == 200, response.text

    assert deleted_filters == [{"owner_id": "alice"}]
    with sqlite_session_factory() as db:
        sessions = {s.owner_username for s in db.scalars(select(chat_models.ChatSession))}
        docs = {d.owner_username for d in db.scalars(select(document_models.UserDocument))}
        feedback = list(db.scalars(select(feedback_models.AnswerFeedback)))
        events = [(e.username, e.action) for e in db.scalars(select(audit.AuditLog))]
    assert sessions == {"bob"} and docs == {"bob"} and feedback == []
    assert ("alice", "data_delete") in events  # the audit log keeps the record
    assert client.get("/documents", headers=alice).json()["documents"] == []
    assert len(client.get("/documents", headers=bob).json()["documents"]) == 1
