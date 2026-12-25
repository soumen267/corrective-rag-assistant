# Limitations and Next Steps

[Back to the README](../README.md)

| Current limitation | Next step |
|---|---|
| Answer quality was scored once, on 10 answers, by a weak local judge that shares a model family with the generator, and by hand | Use a stronger, separate judge model, score the full in-scope set, and include the groundedness check |
| The benchmark is small and written by one author | Add a harder, independently written question set |
| No evaluation or red-team score can stop a deploy: CI runs mocked tests only | Run retrieval, RAGAS and a fixed red-team subset in CI, and fail the deploy under a threshold |
| The groundedness judge gives one verdict for the whole answer and never sees the question | Check claim by claim, with a stronger model, and sample real traffic |
| A red-team run on a 3B model showed 4 of 10 injections succeeding (forged tags, role hijack, a document link, and an injection in the question in flag mode) | Allow only listed URLs in answers, fence the question like the documents, try `INPUT_GUARD=block`, and repeat the run on Bedrock and a larger model |
| Grading is still one LLM call per uncertain chunk, and on CPU Ollama the parallel calls queue | Batch grading with structured output, and score the reranker thresholds on the benchmark |
| The score thresholds were tuned on one small PDF | Tune and verify them on the 55-question set before enabling them in production |
| The two-model cascade is slow on CPU and relies on a weak groundedness judge | Escalate only on declined answers, or use a stronger judge; measure it on Bedrock |
| Login limits, `/chat` limits and the answer cache live in one process and reset on restart. A cached answer also uses a `/chat` slot, and nothing caps total spend | Use shared storage such as Redis if more than one worker runs, and add an AWS Budget alert |
| The audit log is thin (no retry count or escalation), graph steps use `print` and their lines carry no request ID, and the log and feedback have no viewer or retention rule | Add structured logs, a richer audit row, an admin-only viewer and a clean-up policy |
| No personal-data checks on uploads, and "Delete my data" keeps the login account | Add an upload check or warning, and full account deletion |
| Responses are not streamed | Add streaming |
| A document change clears the cached BM25 indexes for all users | Refresh only the affected user's index |
| Document and index updates are not fully transactional | Add background indexing with recovery |
| The web app keeps the JWT in `sessionStorage` | Use an httpOnly cookie and a strict Content-Security-Policy |
| Tests mock external services | Add integration tests with real MySQL, Chroma and an LLM |
| Missing database migrations (new tables are created at startup) | Add Alembic |
| Single server with no automatic rollback | Use managed storage, monitoring and safer releases |
