# Design

[Back to the README](../README.md)

## How a question is answered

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

The workflow is defined in [rag_graph.py](../src/rag_graph.py). The diagram shows the
default settings.

| Stage | Details |
|---|---|
| Ingestion | TXT, Markdown and PDF; 500-character chunks with 100 overlap; deterministic chunk IDs |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2`, stored in Chroma |
| Hybrid search | Up to 5 vector results (distance cutoff 0.9) and 5 BM25 results, fused with RRF (`k = 60`) |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2`; keeps the top 3 |
| Corrective retry | Rewrites the query and searches **wider**: 20 candidates (10 from each search), no vector distance cutoff, and the top 5 kept after reranking. The number of retries is `RAG_MAX_RETRIES` (default `1`, at most `3`) |
| Grading | One LLM call per chunk, run in parallel; only relevant chunks reach the answer model. Optional reranker-score thresholds decide clear cases without a call (see [Speed and Cost Controls](performance.md)) |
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

## System architecture

```mermaid
flowchart LR
    U[Browser: HTML, CSS, JavaScript] -->|REST with JWT| API[FastAPI]
    API --> AUTH[Authentication and ownership checks]
    API --> GRAPH[LangGraph RAG workflow]
    API --> DB[(MySQL: users, sessions, documents, revoked tokens, audit log, feedback)]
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

## Engineering decisions and trade-offs

| Decision | Reason | Trade-off |
|---|---|---|
| Hybrid retrieval | Covers both meaning and exact terms | Two retrieval paths to maintain |
| Reciprocal Rank Fusion | Vector distance and BM25 scores are not comparable | Ignores how large the score differences are |
| Cross-encoder on a few candidates | Reads the query and chunk together | Too slow to run over the whole collection |
| LLM relevance grading | Search always returns something, so a rejection step is needed | One call per chunk adds delay and cost |
| LangGraph | Routing and retry are explicit and testable | More structure than a plain chain needs |
| One corrective retry by default | Bounds delay and cost | A question that needs more attempts is declined. `RAG_MAX_RETRIES` raises it, up to 3 |
| Ollama or Bedrock | Local development with Ollama, hosted model in the cloud | Models behave differently, so each needs its own testing |
| Local embeddings and reranker | No per-call API fee | The server needs the memory and CPU to run them |
| Optional score thresholds before LLM grading | The reranker score already separates clear matches from clear misses, and grading was the slowest step | Thresholds need tuning per corpus, and a wrong value can drop a useful chunk |
| In-memory answer cache with no history | Repeats are instant and cannot leak across users or outlive a document change | Lost on restart; a repeated question gets the same answer until it expires |
| Single server and local Chroma | Simple and inexpensive to run | One point of failure; does not scale horizontally |

**LLM calls add up.** A typical first question with three chunks makes five calls:
three to grade, one to answer and one to check. Follow-ups add a rewrite, and a
corrective retry adds more. Grading calls now run in parallel, which helps most on
a hosted model. On a CPU-only Ollama they still queue behind each other.

## Problems found and what changed

| Observation | Response |
|---|---|
| The benchmark showed that the distance cutoff caused many vector-search misses | Measured it with and without the cutoff. BM25 covers these cases in the hybrid pipeline; the cutoff itself is still in place |
| With llama3.2 (3B), a longer rubric prompt judged every answer unsupported | Replaced it with a short yes/no fact-check prompt, which separated cases in manual checks |
| On the deployed app, "Hello" was searched like a question | Messages that are only a greeting now get a fixed reply with no search or LLM call |
| The model sometimes declined but still cited a source | Sources are removed when the whole reply is the standard decline sentence |
| On CPU Ollama a question took about 29 seconds and grading was two thirds of it | Added parallel grading, optional score thresholds, and timing logs. Measured a drop to about 6 seconds on one question |
| Repeating a question took as long as the first time, and answers differed | Differences came from chat history (it triggers a query rewrite). Added a cache for questions with no history. A repeat inside the same chat is deliberately not cached |
| The status dot stayed "Offline" after a server restart | The health check ran once at page load. It now repeats every 30 seconds |

## Project structure

```text
corrective-rag-assistant/
├── src/                     # FastAPI app, RAG workflow, auth, data models
├── frontend/                # HTML, CSS and JavaScript chat interface
├── tests/                   # Offline pytest suite
├── eval/                    # Benchmark corpus and labelled questions, and eval/redteam (poisoned documents)
├── deploy/                  # Server update script used by the deploy job
├── .github/workflows/       # Tests and optional AWS deployment
├── screenshots/
├── Dockerfile               # Container image for the API
├── .env.example             # Configuration template
├── GOVERNANCE.md            # Intended use, data handling, controls and gaps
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
| `input_guard.py`, `output_guard.py` | Checks on the question before search and on the answer before it is returned |
| `llm.py` | Ollama or Bedrock selection, fast and large model tiers |
| `answer_cache.py`, `chat_limits.py` | In-memory answer cache and per-user `/chat` limits |
| `audit.py`, `feedback_models.py` | Audit log and answer feedback tables |
| `request_context.py` | Per-request ID shared by logs and audit rows |
| `prompt_safety.py` | Handling of untrusted text in prompts |
| `api.py`, `auth.py`, `auth_routes.py` | API, login, tokens and user management |
| `knowledge_base.py`, `vector_store.py` | Per-user document indexing |
| `database.py`, `*_models.py` | Database connection and tables |
| `compare_retrieval.py`, `evaluate_retrieval.py`, `eval_env.py` | Retrieval benchmark |
| `evaluate_redteam.py` | Prompt-injection red team (needs a running model) |
