# Plan

Roadmap for the Corrective RAG Assistant. Derived from [guides/limitations.md](guides/limitations.md). Items are ordered by priority; tick them off as they land.

## Current state

- Hybrid retrieval, corrective retry, grading, groundedness check, citations, input/output guards, audit log, feedback, answer cache, model cascade: **done**
- 327 offline tests, 55-question retrieval benchmark (hybrid + rerank: Hit@3 100%), red-team suite
- Deployed to AWS EC2 with Bedrock; GitHub Actions runs tests and an optional deploy job

## Phase 1: Quality gates (highest value)

Goal: a bad change can't ship unnoticed.

- [x] Run retrieval benchmark in CI and fail under a Hit@3 / MRR threshold (0.95 each)
- [ ] Run a fixed red-team subset in CI (against a mocked or small model) and fail on regressions
- [ ] Tune and verify reranker-score grading thresholds (`GRADER_SKIP_SCORE`, `GRADER_REJECT_SCORE`) on the 55-question set before enabling in production
- [ ] Add an independently written, harder question set (current set has one author)

## Phase 2: Answer quality and safety

- [ ] Re-score answer quality (RAGAS) on the full in-scope set with a stronger, separate judge model; include the groundedness check
- [ ] Groundedness: claim-by-claim check with a stronger model; give the judge the question
- [ ] Prompt injection: allow-list URLs in answers, fence the question like documents, trial `INPUT_GUARD=block`, repeat red team on Bedrock and a larger model (4 of 10 injections succeeded on a 3B model)
- [ ] Cascade: escalate only on declined answers or use a stronger judge; measure on Bedrock

## Phase 3: Operations and observability

- [x] Fix database pool exhaustion: `/chat` holds the login check's connection while it waits for the model, so ten chats at once fail (found by `src/load_test.py`)
- [x] Let a document with identical chunks upload (repeats are indexed once)
- [x] Request ID per request, total request time in logs and in the chat audit row
- [x] Log graph steps instead of `print`, and keep question text out of logs
- [x] Optional local tracing of model calls and token counts (`RAG_TRACING`)
- [ ] Structured logs with the request ID on graph lines, add retries and escalation to the audit row
- [ ] Admin-only viewer for audit log and feedback; retention/clean-up policy
- [ ] AWS Budget alert (nothing caps total spend today)
- [ ] Shared storage (Redis) for login limits, `/chat` limits and the answer cache, needed before running more than one worker
- [ ] Alembic migrations (tables are created at startup today)

## Phase 4: Product and data handling

- [x] Stream progress steps to the web app (`/chat/stream`)
- [ ] Stream the answer text itself, which needs checks that work on partial answers
- [ ] Full account deletion (current "Delete my data" keeps the login)
- [ ] Upload check or warning for personal data
- [x] Refresh only the affected user's BM25 index on document change
- [ ] Background indexing with recovery so document and index updates are transactional
- [x] Optional Pydantic verdicts for the grader and groundedness check (`RAG_STRUCTURED_VERDICTS`)
- [ ] Compare structured and one-word verdicts on a real model before turning it on
- [ ] Batch grading with structured output to cut per-chunk LLM calls

## Phase 5: Hardening and delivery

- [ ] Move JWT from `sessionStorage` to an httpOnly cookie, add a strict Content-Security-Policy
- [ ] Integration tests with real MySQL, Chroma and an LLM (separate from the offline suite)
- [ ] Managed storage, monitoring and automatic rollback for releases

## Housekeeping

- [ ] Move root-level `test_auth_flow.py` / `test_rag_project.py` into `tests/` or remove them if redundant
- [ ] Decide whether `P0_PROGRESS.md` should be archived (it predates multi-user isolation, which is now implemented)
- [ ] Keep README and `guides/` test count and benchmark numbers in sync with changes

## Working rules for each item

1. Add or update offline tests first or alongside the change.
2. Keep new behaviour behind a setting that defaults to current behaviour; document it in `.env.example` and the README's Configure table.
3. Update `guides/limitations.md` when an item is completed.
