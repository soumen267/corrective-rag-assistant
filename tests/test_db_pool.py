"""A request must not keep a database connection while it waits for the model."""

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import QueuePool

import api
from document_models import UserDocument


@pytest.fixture()
def sqlite_session_factory(tmp_path):
    """Replace the shared fixture with a one-connection pool, so holding shows."""
    import audit  # noqa: F401
    import chat_models  # noqa: F401
    import document_models  # noqa: F401
    import feedback_models  # noqa: F401
    import token_store  # noqa: F401
    import user_models  # noqa: F401
    from database import Base

    engine = create_engine(
        f"sqlite:///{(tmp_path / 'pool.db').as_posix()}",
        connect_args={"check_same_thread": False},
        poolclass=QueuePool,
        pool_size=1,
        max_overflow=0,
        pool_timeout=2,
    )
    Base.metadata.create_all(engine)

    yield sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

    engine.dispose()


def test_chat_holds_no_connection_while_the_model_answers(
    client, auth_headers, sqlite_session_factory, monkeypatch
):
    pool = sqlite_session_factory.kw["bind"].pool
    held = []

    def fake_run_graph(question, history, owner_id):
        held.append(pool.checkedout())
        return "An answer.", [], True

    monkeypatch.setattr(api, "run_graph", fake_run_graph)

    response = client.post(
        "/chat", headers=auth_headers(), json={"question": "What is the policy?"}
    )

    assert response.status_code == 200, response.text
    assert held == [0]


def test_upload_holds_no_connection_while_indexing(
    client, auth_headers, sqlite_session_factory, monkeypatch
):
    pool = sqlite_session_factory.kw["bind"].pool
    held = []

    def fake_index_file(file_path, owner_id, display_name):
        held.append(pool.checkedout())
        return 1

    monkeypatch.setattr(api, "index_file", fake_index_file)
    monkeypatch.setattr(api, "delete_file_from_index", lambda *args, **kwargs: None)
    headers = auth_headers()

    def upload(text):
        response = client.post(
            "/documents",
            headers=headers,
            files={"file": ("policy.txt", text, "text/plain")},
        )
        assert response.status_code == 200, response.text
        return response.json()["message"]

    assert upload(b"first") == "Document indexed successfully."
    assert upload(b"second") == "Document updated successfully. Version: 2."
    assert upload(b"second") == "Document is unchanged. Existing index was retained."
    assert held == [0, 0]


def test_upload_updates_a_record_created_while_indexing(
    client, auth_headers, sqlite_session_factory, monkeypatch, tmp_path
):
    def fake_index_file(file_path, owner_id, display_name):
        # Another upload of the same name finishes first.
        with sqlite_session_factory() as db:
            db.add(
                UserDocument(
                    owner_username=owner_id,
                    original_filename=display_name,
                    stored_path=(tmp_path / "other.txt").as_posix(),
                    file_hash="0" * 64,
                    version=1,
                )
            )
            db.commit()
        return 1

    monkeypatch.setattr(api, "index_file", fake_index_file)
    monkeypatch.setattr(api, "delete_file_from_index", lambda *args, **kwargs: None)

    response = client.post(
        "/documents",
        headers=auth_headers(),
        files={"file": ("policy.txt", b"mine", "text/plain")},
    )

    assert response.status_code == 200, response.text
    assert response.json()["message"] == "Document updated successfully. Version: 2."


def test_routes_sharing_the_login_session_still_work(client, auth_headers):
    response = client.get("/auth/me", headers=auth_headers())

    assert response.status_code == 200, response.text
    assert response.json()["username"] == "alice"
