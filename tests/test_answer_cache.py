"""Answer cache: hits, isolation, invalidation, and what is never cached."""

import time

import answer_cache
import api
from citations import Citation
from rag_graph import RAGAnswer


def _counting_graph(monkeypatch, grounded=True):
    calls = []

    def fake(question, history, owner_id):
        calls.append((question, owner_id))
        return RAGAnswer(f"answer {len(calls)}", [], grounded)

    monkeypatch.setattr(api, "run_graph", fake)
    return calls


def _ask(client, headers, question, session_id=None):
    body = {"question": question}
    if session_id:
        body["session_id"] = session_id
    response = client.post("/chat", headers=headers, json=body)
    assert response.status_code == 200, response.text
    return response.json()


def test_repeat_question_is_served_from_cache(client, auth_headers, monkeypatch):
    calls = _counting_graph(monkeypatch)
    headers = auth_headers("alice")

    first = _ask(client, headers, "What is Sanctum?")
    second = _ask(client, headers, "  what is   sanctum  ")  # same after normalising

    assert len(calls) == 1
    assert second["answer"] == first["answer"]
    assert second["session_id"] != first["session_id"]  # still its own chat


def test_cache_is_per_user(client, auth_headers, monkeypatch):
    calls = _counting_graph(monkeypatch)

    _ask(client, auth_headers("alice"), "What is Sanctum?")
    _ask(client, auth_headers("bob"), "What is Sanctum?")

    assert [owner for _, owner in calls] == ["alice", "bob"]


def test_follow_up_with_history_is_never_cached(client, auth_headers, monkeypatch):
    calls = _counting_graph(monkeypatch)
    headers = auth_headers("alice")

    first = _ask(client, headers, "What is Sanctum?")
    _ask(client, headers, "Tell me more", first["session_id"])
    _ask(client, headers, "Tell me more", first["session_id"])

    assert len(calls) == 3


def test_changed_document_invalidates_the_cache(client, auth_headers, monkeypatch):
    calls = _counting_graph(monkeypatch)
    monkeypatch.setattr(api, "index_file", lambda *a, **k: 1)
    headers = auth_headers("alice")

    _ask(client, headers, "What is Sanctum?")
    client.post("/documents", headers=headers, files={"file": ("n.txt", b"new doc")})
    _ask(client, headers, "What is Sanctum?")

    assert len(calls) == 2


def test_thumbs_down_clears_the_users_cache(client, auth_headers, monkeypatch):
    calls = _counting_graph(monkeypatch)
    headers = auth_headers("alice")

    first = _ask(client, headers, "What is Sanctum?")
    client.post(
        "/feedback",
        headers=headers,
        json={"message_id": first["message_id"], "rating": "down"},
    )
    _ask(client, headers, "What is Sanctum?")

    assert len(calls) == 2


def test_ungrounded_answers_are_not_cached(client, auth_headers, monkeypatch):
    calls = _counting_graph(monkeypatch, grounded=False)
    headers = auth_headers("alice")

    _ask(client, headers, "What is Sanctum?")
    _ask(client, headers, "What is Sanctum?")

    assert len(calls) == 2


def test_ttl_zero_disables_the_cache(client, auth_headers, monkeypatch):
    monkeypatch.setenv("ANSWER_CACHE_TTL_SECONDS", "0")
    calls = _counting_graph(monkeypatch)
    headers = auth_headers("alice")

    _ask(client, headers, "What is Sanctum?")
    _ask(client, headers, "What is Sanctum?")

    assert len(calls) == 2


def test_entries_expire_and_size_is_bounded(monkeypatch):
    monkeypatch.setenv("ANSWER_CACHE_TTL_SECONDS", "0.05")
    monkeypatch.setenv("ANSWER_CACHE_MAX", "2")

    answer_cache.put("a", "alice", "A")
    assert answer_cache.get("a") == "A"
    time.sleep(0.08)
    assert answer_cache.get("a") is None

    monkeypatch.setenv("ANSWER_CACHE_TTL_SECONDS", "60")
    for key in ("k1", "k2", "k3"):
        answer_cache.put(key, "alice", key)
    assert answer_cache.get("k1") is None  # oldest evicted
    assert answer_cache.get("k3") == "k3"


def test_cache_hit_is_audited(client, auth_headers, monkeypatch, sqlite_session_factory):
    import audit
    from sqlalchemy import select

    _counting_graph(monkeypatch)
    headers = auth_headers("alice")
    _ask(client, headers, "What is Sanctum?")
    _ask(client, headers, "What is Sanctum?")

    with sqlite_session_factory() as db:
        details = [r.detail for r in db.scalars(select(audit.AuditLog)) if r.action == "chat"]
    assert "cached=True" not in details[0] and "cached=True" in details[1]


def test_changing_the_input_guard_mode_changes_the_cache_key(monkeypatch, tmp_path):
    import knowledge_base

    monkeypatch.setattr(knowledge_base, "DATA_DIRECTORY", tmp_path / "data")
    monkeypatch.delenv("INPUT_GUARD", raising=False)
    flag_key = answer_cache.make_key("alice", "Q?", "m")
    monkeypatch.setenv("INPUT_GUARD", "block")

    assert answer_cache.make_key("alice", "Q?", "m") != flag_key
