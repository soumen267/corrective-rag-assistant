# Corrective RAG Assistant

[![Tests](https://github.com/soumen267/corrective-rag-assistant/actions/workflows/tests.yml/badge.svg)](https://github.com/soumen267/corrective-rag-assistant/actions/workflows/tests.yml)

A full-stack **Retrieval-Augmented Generation (RAG)** application. Users upload
their own documents, ask questions in a chat interface, and get answers with
source citations.

It does more than "search, then ask an LLM": it combines two kinds of search,
checks whether the retrieved text is relevant, retries once when it is not,
declines when nothing relevant is found, and then checks the answer against its
sources.

It runs **locally with Ollama** or on **AWS with Amazon Bedrock**, selected by one
setting. It has been deployed to an AWS EC2 server using Bedrock.

![Signed-in dashboard with the per-user knowledge base and document upload](screenshots/Dashboard.JPG)

## At a Glance

| Area | What is built |
|---|---|
| **Retrieval** | Chroma vector search and BM25 keyword search, merged with Reciprocal Rank Fusion, then reranked by a cross-encoder |
| **Workflow** | LangGraph with conditional routing, one corrective retry and a fallback answer |
| **Answer controls** | Relevance grading, context-only prompt, structured citations, groundedness check |
| **Security** | Input guard on questions (flags injection phrasing by default, can block), output guard on answers (blocks prompt leaks, removes exfiltration links and images, redacts credentials), untrusted-text fencing, per-user `/chat` limits ([details](guides/security.md)) |
| **LLM** | Ollama (local) or Amazon Bedrock (cloud) |
| **Backend** | FastAPI, SQLAlchemy and MySQL / MariaDB |
| **Users** | JWT login, admin-created accounts, per-user document isolation, stored chat history, answer feedback, delete-my-data |
| **Speed** | Parallel chunk grading, optional reranker-score shortcuts, answer cache, startup model preload, per-step timing logs, optional token tracing |
| **Governance** | Audit log, AI-answer notice, data-handling and limitations page ([GOVERNANCE.md](GOVERNANCE.md)) |
| **Quality** | 327 offline tests and a retrieval benchmark with 55 labelled questions |
| **Delivery** | GitHub Actions tests, AWS deployment, optional deploy job, Dockerfile |

## How a Question Is Answered

```mermaid
flowchart TD
    Q[Question] --> G{Only a greeting?}
    G -- Yes --> H[Fixed reply, no search or LLM call]
    G -- No --> R[Rewrite follow-ups as standalone queries]
    R --> S[Hybrid search: vector + BM25]
    S --> F[Reciprocal Rank Fusion]
    F --> X[Cross-encoder reranking: top 3]
    X --> D{LLM grading: any relevant chunk?}
    D -- Yes --> A[Generate answer from relevant chunks]
    D -- "No, first attempt" --> C[Corrective query rewrite]
    C --> S
    D -- "No, after retry" --> N[Decline: not enough information]
    A --> V[Groundedness check]
    V --> O[Answer, citations and grounded flag]
```

The workflow is in [rag_graph.py](src/rag_graph.py). Keyword search catches exact
identifiers that vector search misses, a cross-encoder reorders the candidates,
and an LLM grades each chunk before it can be used. These controls lower the risk
of wrong answers; they do not remove it. See [Design](guides/design.md) for the
stages, architecture, trade-offs and project structure.

## Results

**Retrieval** (bundled corpus of 16 documents, 45 in-scope questions):

| Strategy | Hit@1 | Hit@3 | MRR |
|---|---|---|---|
| Vector only (distance cutoff) | 48.9% | 48.9% | 0.489 |
| Vector only (no cutoff) | 93.3% | 100.0% | 0.963 |
| Hybrid (vector + BM25 + RRF) | 97.8% | 97.8% | 0.978 |
| Hybrid + cross-encoder rerank | **100.0%** | **100.0%** | **1.000** |

The corpus and questions were written together, so these scores are likely
inflated. Method, other results and caveats are in [Evaluation](guides/evaluation.md).

**Speed.** On one CPU-only machine, one question dropped from about 29 seconds to
about 6 with parallel grading and score thresholds. This was a single run, not a
benchmark. See [Speed and Cost Controls](guides/performance.md).

## Lessons From Testing

- The vector distance cutoff caused most vector-search misses. BM25 recovers them
  in the hybrid pipeline.
- With a 3B model, a long groundedness prompt judged every answer unsupported. A
  short yes/no prompt separated the cases in manual checks.
- Grading was two thirds of the response time on CPU, which led to parallel
  grading, optional score thresholds and timing logs.

## Run It Locally

### 1. Prerequisites

- Python 3.10+
- MySQL 8+, MariaDB or XAMPP MySQL
- [Ollama](https://ollama.com), then run `ollama pull llama3.2`
- Git

### 2. Install

```bash
git clone https://github.com/soumen267/corrective-rag-assistant.git
cd corrective-rag-assistant
python -m venv .venv
```

Activate the environment:

```powershell
.venv\Scripts\Activate.ps1      # Windows PowerShell
```

```bash
source .venv/bin/activate       # macOS / Linux
```

```bash
python -m pip install -r requirements.txt
```

### 3. Configure

Create the database (tables are created when the app starts):

```sql
CREATE DATABASE rag_assistant CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
```

Copy the template:

```bash
cp .env.example .env        # Windows: copy .env.example .env
```

| Variable | Required | Purpose |
|---|---|---|
| `RAG_AUTH_SECRET` | yes | JWT signing secret, at least 32 bytes |
| `RAG_ADMIN_USERNAME` / `RAG_ADMIN_PASSWORD_HASH` | for first setup | First admin login |
| `MYSQL_DATABASE`, `MYSQL_USER` | yes | MySQL connection |
| `MYSQL_HOST`, `MYSQL_PORT`, `MYSQL_PASSWORD` | no | Defaults: `127.0.0.1`, `3306`, empty |
| `LLM_PROVIDER` | no | `ollama` (default), `bedrock` or `openai` |
| `LLM_FALLBACK` | no | `openai` uses OpenAI while Ollama is not reachable. Off when empty |
| `OPENAI_API_KEY`, `OPENAI_MODEL` | for OpenAI | Key and model name. When OpenAI is used, questions and document text are sent to it |
| `OPENAI_FAST_MODEL`, `OPENAI_LARGE_MODEL`, `OPENAI_MAX_TOKENS`, `OPENAI_TIMEOUT_SECONDS` | no | Two-model setup, and limits (`1024`, `60`) |
| `BEDROCK_REGION`, `BEDROCK_MODEL_ID` | no | Defaults: `ap-southeast-2`, `apac.amazon.nova-lite-v1:0`. Credentials come from an IAM role or AWS CLI profile |
| `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `OLLAMA_TIMEOUT_SECONDS` | no | Defaults: `http://127.0.0.1:11434`, `llama3.2`, `120` |
| `INPUT_GUARD` | no | `flag` (default), `block` or `off`. See [Security](guides/security.md) |
| `OUTPUT_GUARD`, `OUTPUT_GUARD_REDACT_SECRETS` | no | Answer checks before they are returned. On by default; `off` turns one off |
| `RAG_GROUNDEDNESS_CHECK`, `RAG_BLOCK_UNGROUNDED` | no | Answer check after generation. Defaults `true` and `false`; the second replaces an unsupported answer with the fallback reply |
| `LOG_LEVEL` | no | Server log level. Default `INFO` |
| `RAG_TRACING` | no | `on` logs model calls, token counts and model time per question. Default `off`. See [Speed and Cost Controls](guides/performance.md#tracing) |
| `RAG_STRUCTURED_VERDICTS` | no | `on` makes the grader and groundedness check return a Pydantic verdict, falling back to the one-word reply. Default `off`; answer quality with it on is not measured |
| `RAG_MAX_RETRIES` | no | Corrective retries per question. Default `1`, capped at `3`, `0` turns the retry off |
| `GRADER_SKIP_SCORE`, `GRADER_REJECT_SCORE` | no | Reranker-score thresholds that skip the grading call. Off when empty. See [Speed and Cost Controls](guides/performance.md) |
| `CHAT_RATE_PER_MINUTE`, `CHAT_DAILY_LIMIT` | no | Per-user `/chat` limits. Defaults `10` and `200`; `0` turns one off. A rejected request returns `429` with `Retry-After` |
| `ANSWER_CACHE_TTL_SECONDS`, `ANSWER_CACHE_MAX` | no | Answer cache lifetime (default `3600`, `0` turns it off) and size (default `256`) |
| `OLLAMA_FAST_MODEL`, `OLLAMA_LARGE_MODEL`, `BEDROCK_FAST_MODEL_ID`, `BEDROCK_LARGE_MODEL_ID`, `LLM_CASCADE` | no | Two-model setup. Both default to the main model, which turns the cascade off |
| `CORS_ALLOW_ORIGINS` | no | Comma-separated browser origins; default `http://127.0.0.1:5500,http://localhost:5500`. `*` is refused |
| `RAG_EVAL_OWNER_ID` | only for `src/test_graph.py` | User whose knowledge base the manual script queries |

Generate the signing secret, and the admin password hash (minimum 12 characters):

```bash
python -c "import secrets; print(secrets.token_urlsafe(48))"
python reset_admin_password.py
```

The second command prints the hash for `RAG_ADMIN_PASSWORD_HASH`. It does not
edit `.env`.

### 4. Start

Make sure MySQL and Ollama are running. Start the backend:

```bash
python -m uvicorn api:app --app-dir src --reload
```

Start the frontend in a second terminal:

```bash
cd frontend
python -m http.server 5500
```

| Service | Address |
|---|---|
| Web app | <http://127.0.0.1:5500> |
| API | <http://127.0.0.1:8000> |
| Swagger documentation | <http://127.0.0.1:8000/docs> |

Sign in with the admin account. There is no public sign-up; an administrator
creates more users with `POST /auth/users`.

The endpoints are listed in [API Endpoints](guides/api.md) and in Swagger at `/docs`.

## Security

- PBKDF2 password hashing, signed JWTs with revocation, login and `/chat` rate limits
- Documents isolated per user; upload checks and path-traversal protection
- Untrusted document text is fenced and sanitised; input and output guards
- Audit log without question text, answer feedback and "Delete my data"

In one red-team run on a 3B local model, **4 of 10 prompt-injection attacks
succeeded** against the default settings. Treat uploaded documents and model
output as untrusted. See [Security](guides/security.md) and
[GOVERNANCE.md](GOVERNANCE.md).

## Testing and Deployment

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The tests run offline with mocked models and in-memory SQLite, and GitHub Actions
runs them on pushes to `main` and on pull requests. See [Testing](guides/testing.md).
A second job runs the retrieval benchmark and fails below Hit@3 0.95 or MRR 0.95
([details](guides/evaluation.md#ci-quality-gate)).

The app has run on a single AWS EC2 server with Nginx, MariaDB and Amazon Bedrock
(`LLM_PROVIDER=bedrock`), with an optional automatic deploy job. AWS resources are
billable. See [Deployment](guides/deployment.md).

## Observability

Two optional tools, both off by default:

- **Local token tracing** (`RAG_TRACING=on`): model calls, tokens and time per
  question, written to the server log. Nothing leaves the server.
- **LangSmith** (`LANGSMITH_TRACING=true`): each workflow step and model call
  with its timing, in a web dashboard. It is an outside service, so keep the
  `LANGSMITH_HIDE_*` settings on to withhold prompts, answers and document text.

LangSmith was tried once on a local run (29 December 2026, Gemini through the
OpenAI-compatible endpoint, APAC region): traces showed every step and its
timing, with no inputs or outputs. It has not been tried with Bedrock or on the
deployed server, and what error messages carry was not checked. Setup is in
[Speed and Cost Controls](guides/performance.md#tracing).

![LangSmith trace of one question: each workflow step with its timing, and inputs and outputs hidden](guides/images/langsmith-trace.png)

One trace from that run. The 23-second query rewrite was a single slow model
call, not typical: the other calls shown took under 1.5 seconds.

## Limitations

- Answer quality was scored on only 10 answers, by a weak local judge.
- The benchmark is small and written by one author.
- CI gates retrieval scores only, so a drop in answer quality or safety cannot stop a deploy.
- Prompt-injection defences are incomplete.
- One server and one worker: limits and the answer cache reset on restart.

The full list with next steps is in [Limitations](guides/limitations.md).

## Tech Stack

| Layer | Technologies |
|---|---|
| AI / RAG | LangChain, LangGraph, SentenceTransformers, Chroma, BM25, CrossEncoder |
| LLM | Ollama (llama3.2), Amazon Bedrock (Nova Lite by default) |
| Backend | Python, FastAPI, Pydantic, Uvicorn, SQLAlchemy, PyMySQL, PyJWT |
| Frontend | HTML, CSS, JavaScript |
| DevOps | GitHub Actions, AWS EC2, IAM, Systems Manager, Nginx, Docker |
