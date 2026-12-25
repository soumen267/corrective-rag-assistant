# Speed and Cost Controls

[Back to the README](../README.md)

Everything below is optional. With no settings added, the app behaves as before,
except that chunk grading is parallel and the answer cache is on.

| Control | What it does | Setting |
|---|---|---|
| Parallel grading | The per-chunk relevance calls run at the same time instead of one after another | always on |
| Reranker-score shortcuts | A chunk scoring at or above the accept threshold is kept, and one at or below the reject threshold is dropped, both without an LLM call. Only the chunks in between are graded | `GRADER_SKIP_SCORE`, `GRADER_REJECT_SCORE` (off until set) |
| Answer cache | A repeated question asked with **no chat history** is answered from memory. The key holds the user, the normalised question, the model and a fingerprint of the user's files, so a changed document or model never serves a stale answer. Follow-ups, answers that failed the groundedness check, and users' answers to each other are never cached. A thumbs-down or "Delete my data" clears the user's entries | `ANSWER_CACHE_TTL_SECONDS` (default `3600`, `0` turns it off), `ANSWER_CACHE_MAX` (default `256`) |
| Client reuse | One model client is reused per set of settings instead of a new client for every call | always on |
| Startup preload | The embedding model and reranker load when the server starts, so the first question is not slow | always on |
| Per-step timing | Each workflow step logs `[TIMING] node=... seconds=...` at INFO level, which shows where a question spends its time. Each request also logs a `[REQUEST]` line with an ID and total seconds, and returns the ID in the `X-Request-ID` header | `LOG_LEVEL` (default `INFO`) |
| Two-model cascade | Rewriting, grading and the groundedness check use a fast model. Answers start on the fast model and are retried **once** on a larger model when the answer is flagged ungrounded, or declines although relevant chunks were found | `OLLAMA_FAST_MODEL` / `OLLAMA_LARGE_MODEL`, `BEDROCK_FAST_MODEL_ID` / `BEDROCK_LARGE_MODEL_ID`, `LLM_CASCADE=off` |

The cache is held in server memory, so it is per process and is emptied on
restart. The app runs one worker, so this is a single cache.

**Measured on one machine (Ollama, `llama3.2`, CPU only, one PDF).** These are
single runs, not a benchmark:

| Question | Before | After |
|---|---|---|
| "Do Sanctum tokens expire by default?" (grading step) | 19.4 s | 0.8 s with both thresholds set to `5` and `-5` |
| Same question, whole request | about 29 s | about 6 s |

**What was not shown:**

- The thresholds were chosen from five questions on one small PDF. Relevant
  chunks scored 1.9 to 9.9 and unrelated questions scored below -10. Run the
  benchmark with them on before relying on them.
- The cascade is **not** recommended on a CPU-only machine. In a test with
  `llama3.2` and `qwen2.5:7b`, a harder question took 300 seconds: the large model
  alone took 153 seconds, and the 3B groundedness judge flagged the large model's
  answer as ungrounded too, so the retry gained nothing. It is intended for
  Bedrock, where a larger model costs seconds. That setup has not been measured.
- The default Bedrock timings have not been measured at all.
