# CLAUDE.md

Guidance for Claude Code when working in this repository. See [README.md](README.md) for the full write-up and [plan.md](plan.md) for the roadmap.

## What this is

Corrective RAG Assistant: a full-stack Retrieval-Augmented Generation app. Users upload TXT/Markdown/PDF documents, chat with them, and get cited answers. Runs locally with Ollama or on AWS with Amazon Bedrock (`LLM_PROVIDER`).

- **Backend:** FastAPI (`src/api.py`), SQLAlchemy + MySQL/MariaDB, JWT auth
- **Workflow:** LangGraph (`src/rag_graph.py`): hybrid search (Chroma vector + BM25, RRF) → cross-encoder rerank → LLM relevance grading → one corrective retry → answer → groundedness check
- **Frontend:** plain HTML/CSS/JS in `frontend/` (no build step)
- **Deploy:** Dockerfile, `deploy/update.sh`, GitHub Actions (`.github/workflows/tests.yml`), see `DEPLOYMENT_AWS.md`

## Commands

Run from the repo root. A virtualenv exists at `.venv`.

```bash
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest                                   # offline suite, no MySQL/Ollama/model download needed
python -m pytest tests/test_rag_graph.py -k retry  # a single test

python -m uvicorn api:app --app-dir src --reload   # API on :8000 (docs at /docs)
cd frontend && python -m http.server 5500          # web app on :5500

python reset_admin_password.py                     # prints a hash for RAG_ADMIN_PASSWORD_HASH
```

Evaluation (needs `requirements-eval.txt`; the benchmark uses a temp store and never touches real data):
`src/evaluate_retrieval.py`, `src/compare_retrieval.py`, `src/evaluate_ragas.py`, `src/evaluate_redteam.py` (red team needs a running model).

## Layout

| Path | Contents |
|---|---|
| `src/` | All backend modules (flat, imported as top-level modules via `--app-dir src`) |
| `tests/` | Offline pytest suite (`pytest.ini` sets `testpaths = tests`) |
| `eval/` | Benchmark corpus, 50 labelled questions, red-team cases |
| `frontend/` | Static web app |
| `guides/` | Detailed documentation linked from the README |
| `deploy/`, `Dockerfile` | Server update script and container build |
| `GOVERNANCE.md` | Data handling, AI-answer notice, limitations |

Root-level `test_auth_flow.py` and `test_rag_project.py` are older scripts outside `tests/`; `src/similarity_demo.py` and `src/test_graph.py` are demos. `P0_PROGRESS.md` is historical.

## Conventions and rules

- **Tests must stay offline.** Mock LLM calls and retrieval models; use in-memory SQLite. Never make tests depend on `.env`, MySQL, Ollama or real documents.
- **Per-user isolation is a hard requirement.** Retrieval requires an owner ID; documents, vectors, BM25 indexes, sessions, cache entries and feedback are scoped per user. Any new query or cache must be keyed by user.
- **Prompt safety.** Document text is fenced and sanitised before entering prompts (`prompt_safety.py`); input and output guards (`input_guard.py`, `output_guard.py`) apply. Don't bypass them when adding prompts or output paths.
- **Don't log or audit question text.** The audit log records events without question content; a failed audit write must never break a request.
- **Secrets.** `.env` is local and must never be committed or printed. Add new settings to `.env.example` and the README's configuration section. No AWS keys in env files; use an IAM role or CLI profile.
- **Single worker assumption.** Login throttling, `/chat` limits and the answer cache are in-process. Anything that needs cross-process state is a plan item (Redis), not a quiet change.
- **Behaviour changes need tests**, and README and `guides/` numbers (test count, benchmark results) should be updated if they change.
- **Keep new LLM-call steps optional/configurable** via env settings, with the default preserving current behaviour.
- **Record every bug fix.** Add an entry to `guides/bug-fixes.md` with the date, problem, cause, fix, tests and anything not yet verified. Append to the existing file; don't create a new one per bug.

## Working agreements

- Do not commit or push; the user does that themselves.
- AWS app fixes go only in this repo (`rag-learning`); the copies under other htdocs folders are stale.
- Prefer small, focused edits; match the existing flat module style in `src/`.
