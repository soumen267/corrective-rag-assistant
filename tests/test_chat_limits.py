"""/chat rate limit and daily cap."""

import pytest

import api
import chat_limits
from rag_graph import RAGAnswer


@pytest.fixture()
def clock(monkeypatch):
    state = {"now": 1000.0}
    monkeypatch.setattr(chat_limits, "_now", lambda: state["now"])
    return state


@pytest.fixture()
def fake_graph(monkeypatch):
    calls = []

    def fake(question, history, owner_id):
        calls.append(question)
        return RAGAnswer("A", [], True)

    monkeypatch.setattr(api, "run_graph", fake)
    return calls


def ask(client, headers, n=0):
    return client.post("/chat", headers=headers, json={"question": f"Question {n}?"})


def test_burst_limit_rejects_with_retry_after(client, auth_headers, clock, fake_graph, monkeypatch):
    monkeypatch.setenv("CHAT_RATE_PER_MINUTE", "3")
    headers = auth_headers("alice")

    assert [ask(client, headers, i).status_code for i in range(3)] == [200, 200, 200]
    blocked = ask(client, headers, 3)

    assert blocked.status_code == 429
    assert int(blocked.headers["Retry-After"]) >= 1
    assert len(fake_graph) == 3  # the rejected question never reached the model


def test_burst_limit_clears_after_a_minute(client, auth_headers, clock, fake_graph, monkeypatch):
    monkeypatch.setenv("CHAT_RATE_PER_MINUTE", "2")
    headers = auth_headers("alice")

    ask(client, headers, 0), ask(client, headers, 1)
    assert ask(client, headers, 2).status_code == 429
    clock["now"] += 61

    assert ask(client, headers, 3).status_code == 200


def test_daily_cap_rolls_over_after_24_hours(client, auth_headers, clock, fake_graph, monkeypatch):
    monkeypatch.setenv("CHAT_RATE_PER_MINUTE", "0")
    monkeypatch.setenv("CHAT_DAILY_LIMIT", "2")
    headers = auth_headers("alice")

    ask(client, headers, 0), ask(client, headers, 1)
    blocked = ask(client, headers, 2)
    assert blocked.status_code == 429 and "Daily" in blocked.json()["detail"]

    clock["now"] += 24 * 60 * 60 + 1
    assert ask(client, headers, 3).status_code == 200


def test_limits_are_per_user(client, auth_headers, clock, fake_graph, monkeypatch):
    monkeypatch.setenv("CHAT_RATE_PER_MINUTE", "1")
    alice, bob = auth_headers("alice"), auth_headers("bob")

    assert ask(client, alice).status_code == 200
    assert ask(client, alice, 1).status_code == 429
    assert ask(client, bob).status_code == 200


def test_zero_turns_the_limits_off(client, auth_headers, clock, fake_graph, monkeypatch):
    monkeypatch.setenv("CHAT_RATE_PER_MINUTE", "0")
    monkeypatch.setenv("CHAT_DAILY_LIMIT", "0")
    headers = auth_headers("alice")

    assert all(ask(client, headers, i).status_code == 200 for i in range(15))


def test_rejection_is_audited_once_per_minute(client, auth_headers, clock, fake_graph, monkeypatch, sqlite_session_factory):
    import audit
    from sqlalchemy import select

    monkeypatch.setenv("CHAT_RATE_PER_MINUTE", "1")
    headers = auth_headers("alice")

    ask(client, headers, 0)
    for i in range(5):
        ask(client, headers, i + 1)

    with sqlite_session_factory() as db:
        rows = [r for r in db.scalars(select(audit.AuditLog)) if r.action == "chat_rate_limited"]
    assert len(rows) == 1 and rows[0].detail == "limit=minute"


def test_invalid_settings_fall_back_to_defaults(monkeypatch):
    monkeypatch.setenv("CHAT_RATE_PER_MINUTE", "lots")
    monkeypatch.setenv("CHAT_DAILY_LIMIT", "-5")

    assert chat_limits._limit("CHAT_RATE_PER_MINUTE", 10) == 10
    assert chat_limits._limit("CHAT_DAILY_LIMIT", 200) == 0  # negative means off
