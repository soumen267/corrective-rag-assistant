"""/chat/stream reports progress and sends only the checked answer."""

import json

import api
import progress
from rag_graph import RAGAnswer

QUESTION = {"question": "When are invoices paid?"}


def fake_graph(question, history, owner_id):
    for step in ("input_guard", "retrieve", "generate", "output_guard"):
        progress.report(step)
    return RAGAnswer("Monthly.", [], True)


def events(response):
    return [json.loads(line) for line in response.text.splitlines()]


def test_progress_lines_then_the_answer(client, auth_headers, monkeypatch):
    monkeypatch.setattr(api, "run_graph", fake_graph)

    response = client.post("/chat/stream", headers=auth_headers(), json=QUESTION)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/x-ndjson")
    *statuses, result = events(response)
    assert [s["message"] for s in statuses] == [
        "Searching your documents...",
        "Writing the answer...",
    ]
    assert result["type"] == "result"
    assert result["data"]["answer"] == "Monthly."
    assert result["data"]["session_id"]


def test_a_failure_after_progress_is_sent_as_an_error(client, auth_headers, monkeypatch):
    def broken(question, history, owner_id):
        progress.report("retrieve")
        raise RuntimeError("model down: secret detail")

    monkeypatch.setattr(api, "run_graph", broken)

    response = client.post("/chat/stream", headers=auth_headers(), json=QUESTION)

    assert events(response)[-1] == {
        "type": "error",
        "detail": "Unable to process the question.",
    }
    assert "secret detail" not in response.text


def test_a_refused_request_keeps_its_status_code(client, auth_headers, monkeypatch):
    monkeypatch.setattr(api, "run_graph", fake_graph)

    response = client.post(
        "/chat/stream", headers=auth_headers(), json={"question": "   "}
    )

    assert response.status_code == 422


def test_it_requires_a_login(client):
    assert client.post("/chat/stream", json=QUESTION).status_code == 401


def test_the_real_graph_reports_its_steps():
    import rag_graph

    seen = []
    token = progress.listener.set(seen.append)
    try:
        rag_graph.timed("retrieve", lambda state: {})({})
    finally:
        progress.listener.reset(token)

    assert seen == ["Searching your documents..."]
