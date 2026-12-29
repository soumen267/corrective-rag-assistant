"""Load test of the app's own code: chat, upload and BM25 rebuild times.

    python src/load_test.py
    python src/load_test.py --levels 1,10 --large-kb 100   # quicker

The language model is replaced by a fake that waits a fixed time, so the run is
free and offline. The embedding and reranker models are the real ones (they
must already be downloaded). Data goes to a temporary directory and SQLite
replaces MySQL: nothing real is read, changed or sent anywhere.

The server and the simulated users share one Python process, and SQLite is not
MySQL, so compare results between runs on one machine rather than treating them
as production capacity.
"""

import argparse
import contextlib
import json
import logging
import os
import random
import socket
import sys
import tempfile
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

USERS = 10
PASSWORD = "load-test-password"
TOPICS = ["invoices", "holidays", "passwords", "expenses", "laptops", "parking"]


class FakeReply:
    def __init__(self, content: str) -> None:
        self.content = content


class FakeLLM:
    """Stands in for Ollama or Bedrock: waits, then gives a passing reply."""

    def __init__(self, delay: float) -> None:
        self.delay = delay
        self.calls = Counter()
        self._lock = threading.Lock()

    def invoke(self, messages) -> FakeReply:
        system = str(messages[0].content)
        everything = "\n".join(str(message.content) for message in messages)
        if "relevance grader" in system:
            kind, reply = "grade", "relevant"
        elif "yes or no" in everything:
            kind, reply = "groundedness", "yes"
        else:
            kind, reply = "answer", "This is a load test answer [1]."
        time.sleep(self.delay)
        with self._lock:
            self.calls[kind] += 1
        return FakeReply(reply)


def percentile(values: list[float], fraction: float) -> float:
    """Nearest-rank percentile; 0 for no values."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, -(-len(ordered) * fraction // 1))
    return ordered[int(rank) - 1]


def make_document(kilobytes: int, seed: int) -> str:
    words = TOPICS + "the policy team request approval monthly form office".split()
    rng = random.Random(seed)
    paragraphs, size = [], 0
    while size < kilobytes * 1024:
        topic = rng.choice(TOPICS)
        body = " ".join(rng.choice(words) for _ in range(60))
        # The number keeps every chunk distinct: repeats are indexed only once.
        number = len(paragraphs) + 1
        paragraph = f"## Rules about {topic} ({number})\n\n{body}.\n\n"
        paragraphs.append(paragraph)
        size += len(paragraph)
    return "".join(paragraphs)


def isolate_environment(root: Path) -> None:
    """Set everything that keeps the run away from real services and data.

    Must run before any application module is imported: python-dotenv does not
    override variables that are already set.
    """
    os.environ.update(
        {
            "RAG_AUTH_SECRET": "load-test-secret-" + "x" * 40,
            "RAG_ADMIN_USERNAME": "",
            "MYSQL_DATABASE": "load_test_unused",
            "MYSQL_USER": "unused",
            "MYSQL_PASSWORD": "",
            "CHAT_RATE_PER_MINUTE": "0",
            "CHAT_DAILY_LIMIT": "0",
            "ANSWER_CACHE_TTL_SECONDS": "0",
            "LOG_LEVEL": "WARNING",
            "HF_HUB_OFFLINE": "1",
            "LANGCHAIN_TRACING_V2": "false",
            "LANGSMITH_TRACING": "false",
            "ANONYMIZED_TELEMETRY": "false",
        }
    )
    os.chdir(root)  # any remaining relative path lands in the temp directory


def build_app(root: Path, fake_llm: FakeLLM):
    """Import the app with SQLite, temporary stores and the fake model."""
    from sqlalchemy import BigInteger, create_engine, event
    from sqlalchemy.ext.compiler import compiles
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import QueuePool

    @compiles(BigInteger, "sqlite")
    def _bigint(_type, _compiler, **_kwargs):
        return "INTEGER"

    import database

    engine = create_engine(
        f"sqlite:///{(root / 'load.db').as_posix()}",
        connect_args={"check_same_thread": False, "timeout": 30},
        poolclass=QueuePool,
        pool_size=database.engine.pool.size(),
        max_overflow=5,
    )
    event.listen(
        engine,
        "connect",
        lambda connection, _: connection.execute("PRAGMA journal_mode=WAL"),
    )
    # Replaced before the other modules import these names.
    database.engine = engine
    database.SessionLocal = sessionmaker(
        bind=engine, autoflush=False, expire_on_commit=False
    )

    import api
    import knowledge_base
    import llm
    import search
    import vector_store

    knowledge_base.DATA_DIRECTORY = root / "data"
    vector_store.VECTOR_STORE_PATH = root / "vector_store"
    search.VECTOR_STORE_PATH = vector_store.VECTOR_STORE_PATH
    llm._llm_for = lambda model_name: fake_llm

    database.Base.metadata.create_all(engine)
    return api.app, database


def create_users(database) -> list[str]:
    from auth import hash_password
    from user_models import User

    names = [f"load{number}" for number in range(USERS)]
    password_hash = hash_password(PASSWORD)
    with database.SessionLocal() as db:
        for name in names:
            db.add(
                User(
                    username=name,
                    email=f"{name}@example.com",
                    password_hash=password_hash,
                    role="user",
                    is_active=True,
                )
            )
        db.commit()
    return names


@contextlib.contextmanager
def running_server(app):
    import uvicorn

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    # lifespan="off": the startup hook talks to MySQL.
    server = uvicorn.Server(
        uvicorn.Config(
            app, host="127.0.0.1", port=port, lifespan="off", log_level="error"
        )
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 30
    while not server.started:
        if not thread.is_alive() or time.time() > deadline:
            raise RuntimeError("The test server did not start.")
        time.sleep(0.05)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=30)


def timed_request(send) -> tuple[float, str]:
    """Return (seconds, outcome), where outcome is 'ok' or the failure."""
    started = time.perf_counter()
    try:
        response = send()
        outcome = "ok" if response.status_code == 200 else str(response.status_code)
    except Exception as error:  # a timeout is a result, not a crash
        outcome = type(error).__name__
    return time.perf_counter() - started, outcome


def upload(client, headers, name: str, text: str) -> tuple[float, str]:
    return timed_request(
        lambda: client.post(
            "/documents",
            headers=headers,
            files={"file": (name, text.encode("utf-8"), "text/markdown")},
        )
    )


def run_chat(client, headers, concurrency: int, total: int, label: str) -> dict:
    def ask(number: int) -> tuple[float, str]:
        topic = TOPICS[number % len(TOPICS)]
        return timed_request(
            lambda: client.post(
                "/chat",
                headers=headers[number % len(headers)],
                json={"question": f"What are the rules about {topic}? ({label} {number})"},
            )
        )

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(ask, range(total)))
    elapsed = time.perf_counter() - started

    good = [seconds for seconds, outcome in results if outcome == "ok"]
    return {
        "label": label,
        "concurrency": concurrency,
        "requests": total,
        "errors": dict(Counter(o for _, o in results if o != "ok")),
        "per_second": round(len(good) / elapsed, 2),
        "p50": round(percentile(good, 0.50), 2),
        "p95": round(percentile(good, 0.95), 2),
        "max": round(max(good, default=0.0), 2),
    }


def measure_bm25(owner: str) -> dict:
    from bm25_search import BM25Search, clear_bm25_cache

    clear_bm25_cache(owner)
    started = time.perf_counter()
    search = BM25Search(owner)
    cold = time.perf_counter() - started

    started = time.perf_counter()
    BM25Search(owner)
    warm = time.perf_counter() - started
    return {"chunks": len(search.chunks), "cold": round(cold, 3), "warm": round(warm, 3)}


def run(args, root: Path) -> dict:
    import httpx

    fake_llm = FakeLLM(args.llm_delay)
    app, database = build_app(root, fake_llm)
    names = create_users(database)
    report = {"llm_delay": args.llm_delay, "uploads": [], "chat": []}

    def say(message: str) -> None:
        print(message, file=sys.__stdout__, flush=True)

    with running_server(app) as base_url, httpx.Client(
        base_url=base_url,
        timeout=args.timeout,
        limits=httpx.Limits(max_connections=max(args.levels) + 10),
    ) as client:
        headers = []
        for name in names:
            token = client.post(
                "/auth/login", json={"username": name, "password": PASSWORD}
            ).json()["access_token"]
            headers.append({"Authorization": f"Bearer {token}"})

        def record_upload(label, user, kilobytes, seed):
            seconds, outcome = upload(
                client, headers[user], f"{label}.md", make_document(kilobytes, seed)
            )
            result = {
                "label": label,
                "kb": kilobytes,
                "seconds": round(seconds, 2),
                "outcome": outcome,
            }
            report["uploads"].append(result)
            say(f"  upload {kilobytes:>5} KB: {seconds:7.2f} s  {outcome}")
            return result

        say("Uploading one small document per user...")
        for user in range(USERS):
            record_upload("small", user, args.small_kb, user)

        say("Warming up models...")
        run_chat(client, headers, 1, 2, "warmup")
        fake_llm.calls.clear()

        for level in args.levels:
            say(f"Chat with {level} at once...")
            report["chat"].append(
                run_chat(client, headers, level, max(level * 3, 20), f"level-{level}")
            )
        chats = sum(row["requests"] for row in report["chat"])
        report["llm_calls_per_question"] = round(sum(fake_llm.calls.values()) / chats, 2)
        report["llm_calls"] = dict(fake_llm.calls)

        say(f"Chat while a {args.large_kb} KB document is indexed...")
        # The last user uploads; the others keep asking.
        uploader = threading.Thread(
            target=record_upload, args=("large", USERS - 1, args.large_kb, 999)
        )
        uploader.start()
        level = min(10, max(args.levels))
        report["chat"].append(
            run_chat(client, headers[:-1], level, max(level * 3, 20), "during-upload")
        )
        uploader.join()

        report["bm25_small_user"] = measure_bm25(names[0])
        report["bm25_large_user"] = measure_bm25(names[-1])

    database.engine.dispose()
    return report


def print_report(report: dict) -> None:
    failed = [row for row in report["uploads"] if row["outcome"] != "ok"]
    large = [row for row in report["uploads"] if row["label"] == "large"]
    small = [row["seconds"] for row in report["uploads"] if row["label"] == "small"]
    print(f"\nUploads: {len(failed)} failed; small median {percentile(small, 0.5)} s")
    for row in large:
        print(f"  large {row['kb']} KB: {row['seconds']} s {row['outcome']}")
    print(f"\nFake model delay: {report['llm_delay']} s per call")
    print(f"Model calls per question: {report['llm_calls_per_question']}")
    print(f"\n{'chat':<15}{'users':>6}{'req':>5}{'req/s':>8}{'p50':>8}{'p95':>8}{'max':>8}  errors")
    for row in report["chat"]:
        print(
            f"{row['label']:<15}{row['concurrency']:>6}{row['requests']:>5}"
            f"{row['per_second']:>8}{row['p50']:>8}{row['p95']:>8}{row['max']:>8}"
            f"  {row['errors'] or '-'}"
        )
    print("\nBM25 index (seconds)")
    for key in ("bm25_small_user", "bm25_large_user"):
        row = report[key]
        print(f"  {row['chunks']:>6} chunks: rebuild {row['cold']}, cached {row['warm']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--levels",
        default="1,10,50",
        type=lambda text: [int(part) for part in text.split(",")],
        help="simultaneous chat users to try (default 1,10,50)",
    )
    parser.add_argument("--llm-delay", type=float, default=0.5, help="seconds per model call")
    parser.add_argument("--small-kb", type=int, default=5)
    parser.add_argument("--large-kb", type=int, default=500)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--json", type=Path, help="also write the results to this file")
    args = parser.parse_args()
    if args.json:
        args.json = args.json.resolve()  # the run changes directory

    logging.disable(logging.INFO)
    started_in = Path.cwd()
    # Windows keeps database handles open briefly; tolerate cleanup failures.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
        root = Path(temp)
        try:
            isolate_environment(root)
            # The graph prints a line per step (and the question): hide that.
            with open(os.devnull, "w", encoding="utf-8") as quiet:
                with contextlib.redirect_stdout(quiet):
                    report = run(args, root)
        finally:
            os.chdir(started_in)

    print_report(report)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
