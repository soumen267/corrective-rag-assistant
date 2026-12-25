# Testing

[Back to the README](../README.md)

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
| Red-team dataset | Cases point at real documents, markers are valid and really appear in the poisoned text, controls have no marker, verdicts are decided correctly |
| Input guard | Phrasing recognised, ordinary questions not flagged, invisible characters removed, flag, block and off modes, a blocked question makes no model or search call, audit rows |
| Output guard | Images, link targets and unknown URLs removed, document URLs kept, credentials redacted, prompt and app-secret leaks blocked with sources dropped, switches work |
| Retry strategy | A retry searches wider, the retry limit comes from the setting and is capped, zero retries declines straight away |
| Chat limits | Burst limit and daily cap, retry delay, per-user counting, limits off at `0`, one audit row per minute |
| Judge and grader parsing | "Relevant." and "Yes, it does" accepted, hedged replies rejected, a decline phrase added to a real answer is still checked |
| Grading shortcuts | Default grades every chunk, thresholds skip calls and keep order, bad values ignored |
| Answer cache | Hits, per-user isolation, no caching of follow-ups, invalidation on document change or thumbs-down, expiry and size limit |
| Audit, feedback, data deletion | Events written without question text, a failed audit write never breaks a request, ratings are per user, deleting one user's data leaves another's |
| Model cascade | Model selection, escalation only once, blocking only after the large model failed |

GitHub Actions runs the tests on pushes to `main`, pull requests and manual runs
([tests.yml](../.github/workflows/tests.yml)).
