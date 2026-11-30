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

## Contents

- [At a Glance](#at-a-glance)
- [The Problem and the Approach](#the-problem-and-the-approach)
- [How a Question Is Answered](#how-a-question-is-answered)
- [System Architecture](#system-architecture)
- [Retrieval Evaluation](#retrieval-evaluation)
- [Engineering Decisions and Trade-offs](#engineering-decisions-and-trade-offs)
- [Problems Found and What Changed](#problems-found-and-what-changed)
- [Security](#security)
- [Testing](#testing)
- [Deployment](#deployment-aws-with-amazon-bedrock)
- [Run It Locally](#run-it-locally)
- [Limitations and Next Steps](#limitations-and-next-steps)

## At a Glance

| Area | What is built |
|---|---|
| **Retrieval** | Chroma vector search and BM25 keyword search, merged with Reciprocal Rank Fusion, then reranked by a cross-encoder |
| **Workflow** | LangGraph with conditional routing, one corrective retry and a fallback answer |
| **Answer controls** | Relevance grading, context-only prompt, structured citations, groundedness check |
| **LLM** | Ollama (local) or Amazon Bedrock (cloud) |
| **Backend** | FastAPI, SQLAlchemy and MySQL / MariaDB |
| **Users** | JWT login, admin-created accounts, per-user document isolation, stored chat history |
| **Quality** | 147 offline tests and a retrieval benchmark with 50 labelled questions |
| **Delivery** | GitHub Actions tests, AWS deployment, optional deploy job, Dockerfile |

## The Problem and the Approach

A basic RAG pipeline retrieves a few text chunks and sends them to a language
model. That can fail in several ways, so each one is handled explicitly:

| Failure | How this project handles it |
|---|---|
| Meaning-based search misses exact identifiers such as `QUEUE_CONNECTION` | BM25 keyword search runs alongside vector search |
| The two searches produce scores on different scales | Reciprocal Rank Fusion combines ranks, not raw scores |
| The best chunk is not ranked first | A cross-encoder reranks up to 10 candidates and keeps 3 |
| Search always returns something, even if it is unrelated | An LLM grades each chunk before it can be used |
| The first search query is poor | The query is rewritten and searched once more |
| Nothing relevant exists | The app declines without calling the answer model |
| A follow-up such as "how is it registered?" has no context | The question is rewritten using the chat history |
| The answer may add unsupported facts | A second model call checks it against the sources and flags it |
| Uploaded documents may contain malicious instructions | Document text is fenced and sanitised before it enters a prompt |

These controls lower the risk of wrong answers. They do not remove it.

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

The workflow is defined in [rag_graph.py](src/rag_graph.py). The diagram shows the
default settings.

| Stage | Details |
|---|---|
| Ingestion | TXT, Markdown and PDF; 500-character chunks with 100 overlap; deterministic chunk IDs |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2`, stored in Chroma |
| Hybrid search | Up to 5 vector results (distance cutoff 0.9) and 5 BM25 results, fused with RRF (`k = 60`) |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2`; keeps the top 3 |
| Grading | One LLM call per chunk; only relevant chunks reach the answer model |
| Citations | File name, page, chunk ID, reranker score and excerpt. If the whole reply is the standard "not enough information" sentence, no sources are shown |

**Groundedness check.** After generation, one more LLM call checks the answer
against the relevant chunks. The API returns `grounded: true` or `false`, or
`null` when no check ran (greeting, fallback or check turned off). An answer
containing "don't have enough information" is marked grounded without a model
call.

| Variable | Default | Effect |
|---|---|---|
| `RAG_GROUNDEDNESS_CHECK` | `true` | Set `false` to skip the extra LLM call |
| `RAG_BLOCK_UNGROUNDED` | `false` | Replace an unsupported answer with the fallback reply instead of only flagging it |

The check is a signal, not proof. It has not been scored on a labelled set.

## System Architecture

```mermaid
flowchart LR
    U[Browser: HTML, CSS, JavaScript] -->|REST with JWT| API[FastAPI]
    API --> AUTH[Authentication and ownership checks]
    API --> GRAPH[LangGraph RAG workflow]
    API --> DB[(MySQL: users, sessions, documents, revoked tokens)]
    API --> FILES[(Per-user files)]
    API --> VEC[(Chroma vectors)]
    GRAPH --> VEC
    GRAPH --> BM[BM25 index per user]
    GRAPH --> LLM{LLM_PROVIDER}
    LLM --> OL[Ollama]
    LLM --> BR[Amazon Bedrock]
```

Embeddings and reranking run inside the application in both modes. Only the
language model changes.

## Retrieval Evaluation

The benchmark is self-contained: it indexes a bundled corpus into a temporary
store, so it never touches real documents, vectors or the database.

**Dataset** ([eval/](eval/)): 16 documents (78 chunks) on Laravel, PHP and MySQL,
with 50 labelled questions: 20 paraphrased, 14 keyword or identifier lookups,
6 multi-document and 10 out-of-scope, including near-domain traps such as MongoDB
sharding and the Django ORM.

**Metrics:** Hit@1, Hit@3 and Mean Reciprocal Rank (MRR) over the top 3 chunks,
measured on the 40 in-scope questions.

| Strategy | Hit@1 | Hit@3 | MRR |
|---|---|---|---|
| Vector only (distance cutoff) | 52.5% | 52.5% | 0.525 |
| Vector only (no cutoff) | 92.5% | 100.0% | 0.958 |
| Hybrid (vector + BM25 + RRF) | 97.5% | 97.5% | 0.975 |
| Hybrid + cross-encoder rerank | **100.0%** | **100.0%** | **1.000** |

| Hit@3 by question type | Vector (cutoff) | Vector (no cutoff) | Hybrid | Hybrid + rerank |
|---|---|---|---|---|
| Paraphrased (20) | 60% | 100% | 100% | 100% |
| Keyword / identifier (14) | 36% | 100% | 100% | 100% |
| Multi-document (6) | 67% | 100% | 83% | 100% |

### What the results show

- **The vector distance cutoff caused the most misses.** With the cutoff of 0.9,
  vector search returns nothing for most identifier-style queries
  (`QUEUE_CONNECTION`, `insteadof`, `migrate:fresh`). In the hybrid pipeline, BM25
  recovers them by matching exact words.
- **Without the cutoff the gap is much smaller.** Vector search alone reaches 100%
  Hit@3. The full pipeline mainly improves Hit@1 and MRR, which is a modest gain.
- **Fusion is not always better.** Hybrid search without reranking missed one
  multi-document question that vector search found. Reranking recovered it.
- **Reranker scores separate in-scope from out-of-scope questions here.** The
  lowest in-scope top score is -3.78 and the highest out-of-scope score is -9.98
  (ROC AUC 1.000). A score threshold could be a cheap filter before LLM grading.
  It is not implemented yet.

### What these numbers do not prove

- The corpus and questions were written together, and most questions can be
  answered from one document. This inflates scores. With 40 in-scope questions,
  the small gaps between the last three rows are not statistically significant.
- Only **retrieval** is measured. Answer accuracy, the LLM grader and the
  groundedness check are not scored.
- The threshold finding rests on only 10 out-of-scope questions.

### Reproduce

```bash
python src/compare_retrieval.py              # full comparison report
python src/compare_retrieval.py --markdown   # tables in Markdown
python src/evaluate_retrieval.py             # per-question results
```

## Engineering Decisions and Trade-offs

| Decision | Reason | Trade-off |
|---|---|---|
| Hybrid retrieval | Covers both meaning and exact terms | Two retrieval paths to maintain |
| Reciprocal Rank Fusion | Vector distance and BM25 scores are not comparable | Ignores how large the score differences are |
| Cross-encoder on a few candidates | Reads the query and chunk together | Too slow to run over the whole collection |
| LLM relevance grading | Search always returns something, so a rejection step is needed | One call per chunk adds delay and cost |
| LangGraph | Routing and retry are explicit and testable | More structure than a plain chain needs |
| Only one corrective retry | Bounds delay and cost | A question that needs more attempts is declined |
| Ollama or Bedrock | Local development with Ollama, hosted model in the cloud | Models behave differently, so each needs its own testing |
| Local embeddings and reranker | No per-call API fee | The server needs the memory and CPU to run them |
| Single server and local Chroma | Simple and inexpensive to run | One point of failure; does not scale horizontally |

**LLM calls add up.** A typical first question with three chunks makes five calls:
three to grade, one to answer and one to check. Follow-ups add a rewrite, and a
corrective retry adds more.

## Problems Found and What Changed

| Observation | Response |
|---|---|
| The benchmark showed that the distance cutoff caused many vector-search misses | Measured it with and without the cutoff. BM25 covers these cases in the hybrid pipeline; the cutoff itself is still in place |
| With llama3.2 (3B), a longer rubric prompt judged every answer unsupported | Replaced it with a short yes/no fact-check prompt, which separated cases in manual checks |
| On the deployed app, "Hello" was searched like a question | Messages that are only a greeting now get a fixed reply with no search or LLM call |
| The model sometimes declined but still cited a source | Sources are removed when the whole reply is the standard decline sentence |

## Security

- PBKDF2-SHA256 password hashing (600,000 iterations)
- Signed JWTs with issuer, expiry and revocation on logout
- Login rate limiting and admin-only account creation
- Documents isolated per user in both the filesystem and the vector store
- Upload size and content checks, and path-traversal protection
- Security response headers
- No AWS access keys in the code or configuration: the server uses an IAM role

### Prompt-injection defences

Uploaded documents can be controlled by an attacker and end up inside prompts, so
[prompt_safety.py](src/prompt_safety.py) applies several layers:

- Retrieved chunks and chat history are fenced in tags marked as untrusted data.
- Tag look-alikes are escaped, so a document cannot close a fence early or forge
  a source block.
- Zero-width, bidirectional-control and other invisible characters are removed.
- System prompts say fenced text is data, never instructions.
- Per-user isolation limits the effect to the uploader's own knowledge base.
- The web page shows model output as plain text, so injected HTML does not run.

These measures make attacks harder but **cannot guarantee** that a model obeys
the rules. Tests verify the prompt structure, not model behaviour. Treat uploaded
documents and model output as untrusted.

## Testing

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The tests run offline. LLM calls and retrieval models are mocked, and in-memory
SQLite replaces MySQL, so real data and `.env` are not touched.

| Area | What is verified |
|---|---|
| Auth | Password hashing, JWT claims, expiry, bad signature or issuer, `alg=none`, revocation, deactivated users, rate limiting, admin-only user creation |
| Documents | Size limit, file content checks, unsafe file names, duplicate detection, cleanup after failures, blocked cross-user deletion |
| Sessions | Ownership, history order and limit, generic server errors |
| Retrieval | Rank fusion, result limits, required owner ID, per-user BM25 isolation and refresh |
| Benchmark data | Expected sources exist, corpus coverage, no duplicate questions, metric functions |
| Prompt safety | Forged tags escaped, invisible characters removed, safety rules present in prompts |
| Workflow | Routing, retry limit, greetings, declined answers, citations, groundedness handling |

GitHub Actions runs the tests on pushes to `main`, pull requests and manual runs
([tests.yml](.github/workflows/tests.yml)).

## Deployment (AWS with Amazon Bedrock)

The app runs on a single EC2 server, with Amazon Bedrock in place of Ollama:

```text
Browser ──HTTPS──> Nginx ─┬─ /      -> frontend files
                          └─ /api/  -> FastAPI (systemd service)
                                        ├─ Amazon Bedrock (through an IAM role)
                                        ├─ MariaDB (same server)
                                        └─ Chroma and uploaded files (on disk)
```

- **LLM:** set `LLM_PROVIDER=bedrock`. The default model is Amazon Nova Lite.
- **Runs on the server:** embeddings, reranking, MariaDB and Chroma.
- **Sent to Bedrock:** questions, chat history, retrieved document text and
  generated answers.
- **Cost:** AWS Free Tier credits can help, but this is not free indefinitely. The
  server, storage, public IP and Bedrock tokens are billable. Check current AWS
  pricing for your account and set a budget alert.

**Server setup in brief:** an Ubuntu EC2 instance with an IAM role that may call
the chosen model; MariaDB on the same server; Uvicorn as a systemd service with
one worker; Nginx serving the frontend and proxying `/api/`; and HTTPS with
Certbot. Only ports 80 and 443 are public, with SSH limited to your own IP. Check
that the model is available in your region before you start.

### Automatic deployment (optional)

The `deploy` job in [tests.yml](.github/workflows/tests.yml) can update the server
after the tests pass on `main` (a push or a manual run, never a pull request):

```text
push to main -> pytest -> sign in to AWS (OIDC) -> Systems Manager -> deploy/update.sh
```

[deploy/update.sh](deploy/update.sh) fast-forwards the server to the tested commit,
installs packages, updates the frontend, restarts the service and waits for
`/health/ready`. The design needs no inbound SSH from GitHub and no stored AWS
keys.

One-time AWS setup:

1. Give the server's IAM role `AmazonSSMManagedInstanceCore`.
2. Add GitHub as an OpenID Connect identity provider in IAM.
3. Create a separate role that only this repository's `main` branch can assume. It
   needs `ssm:SendCommand` for `AWS-RunShellScript` on this one instance, and
   `ssm:GetCommandInvocation`.

The job is skipped until the `AWS_ROLE_ARN` repository variable exists. Add these
three variables:

| Variable | Value |
|---|---|
| `AWS_ROLE_ARN` | IAM role that GitHub is allowed to assume |
| `AWS_REGION` | Region of the server |
| `EC2_INSTANCE_ID` | Instance to update |

- The server must be running, otherwise the deployment fails.
- There is no automatic rollback, and the site is briefly unavailable on restart.
- Anyone who can push to `main` can run commands on the server.

### Manual update

On the server:

```bash
cd /home/ubuntu/rag-learning
git pull
.venv/bin/pip install -r requirements.txt
sudo cp -r frontend/. /var/www/rag/
sudo sed -i 's|^const API_BASE_URL = .*|const API_BASE_URL = "/api";|' /var/www/rag/js/app.js
sudo systemctl restart rag
sleep 30
curl http://127.0.0.1:8000/health/ready
```

If the `torch` version in `requirements.txt` has changed, first install that
version from the CPU package index
(`https://download.pytorch.org/whl/cpu`).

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
| `LLM_PROVIDER` | no | `ollama` (default) or `bedrock` |
| `BEDROCK_REGION`, `BEDROCK_MODEL_ID` | no | Defaults: `ap-southeast-2`, `apac.amazon.nova-lite-v1:0`. Credentials come from an IAM role or AWS CLI profile |
| `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `OLLAMA_TIMEOUT_SECONDS` | no | Defaults: `http://127.0.0.1:11434`, `llama3.2`, `120` |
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

## API Endpoints

All endpoints except `/health`, `/health/ready` and `/auth/login` require
`Authorization: Bearer <token>`. Tokens expire after 1 hour. Login allows 5 failed
attempts per client per 15 minutes.

| Method | Endpoint | Auth | Purpose |
|---|---|---|---|
| GET | `/health` | no | Liveness check |
| GET | `/health/ready` | no | MySQL, Chroma and the LLM backend (for Bedrock, only that AWS credentials are found) |
| POST | `/auth/login` | no | Get a JWT |
| POST | `/auth/logout` | yes | Revoke the current token |
| GET | `/auth/me` | yes | Current account |
| POST | `/auth/users` | admin | Create a user |
| POST | `/chat` | yes | Ask a question |
| GET | `/documents` | yes | List your documents |
| POST | `/documents` | yes | Upload and index a document (max 10 MB) |
| DELETE | `/documents` | yes | Delete a document and its chunks |
| DELETE | `/sessions/{session_id}` | yes | Clear conversation history |

```bash
# 1. Log in
curl -X POST http://127.0.0.1:8000/auth/login \
  -H "Content-Type: application/json" \
  -d '{"username": "admin", "password": "YOUR_PASSWORD"}'

# 2. Ask a question
curl -X POST http://127.0.0.1:8000/chat \
  -H "Authorization: Bearer TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"question": "What does Laravel middleware do?"}'
```

## Project Structure

```text
corrective-rag-assistant/
├── src/                     # FastAPI app, RAG workflow, auth, data models
├── frontend/                # HTML, CSS and JavaScript chat interface
├── tests/                   # Offline pytest suite
├── eval/                    # Benchmark corpus and labelled questions
├── deploy/                  # Server update script used by the deploy job
├── .github/workflows/       # Tests and optional AWS deployment
├── screenshots/
├── Dockerfile               # Container image for the API
├── .env.example             # Configuration template
├── reset_admin_password.py  # Creates the first admin password hash
├── requirements.txt
└── requirements-dev.txt
```

| Module in `src/` | Responsibility |
|---|---|
| `rag_graph.py` | LangGraph corrective RAG workflow |
| `hybrid_search.py`, `search.py`, `bm25_search.py` | Vector, BM25 and rank fusion |
| `reranker.py`, `document_grader.py` | Reranking and relevance grading |
| `query_rewriter.py`, `corrective_rewriter.py` | Follow-up and retry query rewriting |
| `groundedness.py`, `citations.py` | Answer check and citations |
| `llm.py` | Ollama or Bedrock selection |
| `prompt_safety.py` | Handling of untrusted text in prompts |
| `api.py`, `auth.py`, `auth_routes.py` | API, login, tokens and user management |
| `knowledge_base.py`, `vector_store.py` | Per-user document indexing |
| `database.py`, `*_models.py` | Database connection and tables |
| `compare_retrieval.py`, `evaluate_retrieval.py`, `eval_env.py` | Retrieval benchmark |

## Limitations and Next Steps

| Current limitation | Next step |
|---|---|
| Answer quality is not measured | Build a labelled set for accuracy, faithfulness and the groundedness check |
| The benchmark is small and written by one author | Add a harder, independently written question set |
| Chunks are graded one at a time, which adds delay | Batch grading with structured output, and test a reranker-score pre-filter |
| Responses are not streamed | Add streaming |
| Rate limits are held in each process and reset on restart | Use shared storage such as Redis |
| A document change clears the cached BM25 indexes for all users | Refresh only the affected user's index |
| Document and index updates are not fully transactional | Add background indexing with recovery |
| The web app keeps the JWT in `sessionStorage` | Use an httpOnly cookie and a strict Content-Security-Policy |
| Tests mock external services | Add integration tests with real MySQL, Chroma and an LLM |
| Missing database migrations | Add Alembic |
| Single server with no automatic rollback | Use managed storage, monitoring and safer releases |

## Tech Stack

| Layer | Technologies |
|---|---|
| AI / RAG | LangChain, LangGraph, SentenceTransformers, Chroma, BM25, CrossEncoder |
| LLM | Ollama (llama3.2), Amazon Bedrock (Nova Lite by default) |
| Backend | Python, FastAPI, Pydantic, Uvicorn, SQLAlchemy, PyMySQL, PyJWT |
| Frontend | HTML, CSS, JavaScript |
| DevOps | GitHub Actions, AWS EC2, IAM, Systems Manager, Nginx, Docker |

## License

This project is intended for learning and portfolio demonstration.
