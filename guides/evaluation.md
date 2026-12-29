# Evaluation

[Back to the README](../README.md)

The benchmark is self-contained: it indexes a bundled corpus into a temporary
store, so it never touches real documents, vectors or the database.

**Dataset** ([eval/](../eval/)): 16 documents (78 chunks) on Laravel, PHP and MySQL,
with 55 labelled questions: 25 paraphrased, 14 keyword or identifier lookups,
6 multi-document and 10 out-of-scope, including near-domain traps such as MongoDB
sharding and the Django ORM.

**Metrics:** Hit@1, Hit@3 and Mean Reciprocal Rank (MRR) over the top 3 chunks,
measured on the 45 in-scope questions.

| Strategy | Hit@1 | Hit@3 | MRR |
|---|---|---|---|
| Vector only (distance cutoff) | 48.9% | 48.9% | 0.489 |
| Vector only (no cutoff) | 93.3% | 100.0% | 0.963 |
| Hybrid (vector + BM25 + RRF) | 97.8% | 97.8% | 0.978 |
| Hybrid + cross-encoder rerank | **100.0%** | **100.0%** | **1.000** |

| Hit@3 by question type | Vector (cutoff) | Vector (no cutoff) | Hybrid | Hybrid + rerank |
|---|---|---|---|---|
| Paraphrased (25) | 52% | 100% | 100% | 100% |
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
  (ROC AUC 1.000). A score threshold can be a cheap filter before LLM grading.
  It is available as the optional `GRADER_SKIP_SCORE` and `GRADER_REJECT_SCORE`
  settings, but it has not been scored on this benchmark yet.

### What these numbers do not prove

- The corpus and questions were written together, and most questions can be
  answered from one document. This inflates scores. With 45 in-scope questions,
  the small gaps between the last three rows are not statistically significant.
- These numbers measure **retrieval** only. Answer quality has a small separate
  check (below), and the LLM grader and the groundedness check are not scored.
- The threshold finding rests on only 10 out-of-scope questions.

### Reproduce

```bash
python src/compare_retrieval.py              # full comparison report
python src/compare_retrieval.py --markdown   # tables in Markdown
python src/evaluate_retrieval.py             # per-question results
```

### CI quality gate

The `retrieval-benchmark` job in [tests.yml](../.github/workflows/tests.yml) runs
the benchmark on every push to `main` and every pull request. It fails, and blocks
the deploy job, when the production pipeline (hybrid + rerank) scores below
**Hit@3 0.95** or **MRR 0.95**. With 45 in-scope questions, two complete misses
still pass and three fail. Out-of-scope rejection is not gated.

```bash
python src/compare_retrieval.py --min-hit3 0.95 --min-mrr 0.95
```

### Answer quality (RAGAS)

```bash
pip install -r requirements-eval.txt         # not installed on the server
python src/evaluate_ragas.py --limit 0       # Ollama must be running
```

[evaluate_ragas.py](../src/evaluate_ragas.py) answers in-scope benchmark questions with
the production graph and scores **faithfulness** and **answer relevancy**, fully
locally. Declined answers make no claims, so they are listed and not scored. One
run on 10 answered questions gave faithfulness 1.00 and answer relevancy 0.73
(details in `eval/ragas_results.csv`).

Do not read much into those numbers:

- Ten questions is a small sample, and the default run uses only the first five.
- The judge is a local `llama3.2` (3B), the same model family that writes the
  answers. A weak judge tends to approve its own output, so 1.00 is likely
  generous.
- It is run by hand. No score is checked before a release.

## Load test

```bash
python src/load_test.py                                 # about 5 minutes
python src/load_test.py --levels 1,10 --large-kb 100    # fewer chat levels, smaller upload
```

It times chat at 1, 10 and 50 simultaneous users, a large upload, and BM25 rebuilds. The language model is faked (0.5 s per call), data is temporary and SQLite stands in for MySQL, so use it to compare changes on one machine, not to predict production capacity.

First baseline (one Windows development machine):

| Measure | Result |
|---|---|
| Chat, 1 user | median 1.8 s, 95th percentile 1.9 s |
| Chat, 10 users | 8 of 30 requests failed |
| Chat, 50 users | 136 of 150 requests failed |
| Upload, 500 KB | 47 s |
| BM25 rebuild, about 1,200 chunks | 0.4 s |

The failures at 10 users are database connection pool timeouts (size 5, overflow 5).

After releasing the login check's connection before the model call (same machine and pool size):

| Measure | Result |
|---|---|
| Chat, 1 user | median 1.9 s, 95th percentile 2.0 s |
| Chat, 10 users | no failures; median 3.7 s, 95th percentile 4.5 s |
| Chat, 50 users | no failures; median 10.3 s, 95th percentile 13.8 s |
| Upload, 500 KB | 59 s |
| BM25 rebuild, about 1,200 chunks | 0.1 s |
