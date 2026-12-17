"""Score answer quality with RAGAS, fully locally through Ollama.

Run from the project root (Ollama must be running):

    pip install -r requirements-eval.txt
    python src/evaluate_ragas.py              # first 5 in-scope questions
    python src/evaluate_ragas.py --limit 0    # all in-scope questions

Questions are answered by the production graph against the bundled corpus in
a temporary store, so real documents, vectors and the database are untouched.
Set RAGAS_JUDGE_MODEL to judge with a different Ollama model.
"""

import argparse
import contextlib
import os
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Keep everything on this machine.
os.environ["LLM_PROVIDER"] = "ollama"
os.environ["RAGAS_DO_NOT_TRACK"] = "true"
os.environ["LANGSMITH_TRACING"] = "false"

# RAGAS imports a Vertex AI class that langchain-community 0.4 no longer ships.
# Vertex AI is not used here, so an empty placeholder is enough.
_vertexai = types.ModuleType("langchain_community.chat_models.vertexai")
_vertexai.ChatVertexAI = type("ChatVertexAI", (), {})
sys.modules[_vertexai.__name__] = _vertexai

from langchain_ollama import ChatOllama  # noqa: E402
from ragas import EvaluationDataset, evaluate  # noqa: E402
from ragas.embeddings import LangchainEmbeddingsWrapper  # noqa: E402
from ragas.llms import LangchainLLMWrapper  # noqa: E402
from ragas.metrics import Faithfulness, ResponseRelevancy  # noqa: E402
from ragas.run_config import RunConfig  # noqa: E402

from conversation import ConversationHistory  # noqa: E402
from embeddings import get_embedding_model  # noqa: E402
from eval_env import PROJECT_ROOT, isolated_eval_index, load_questions  # noqa: E402
from rag_graph import FALLBACK_ANSWER, rag_graph  # noqa: E402

RESULTS_FILE = PROJECT_ROOT / "eval" / "ragas_results.csv"


def answer_question(question: str, owner_id: str) -> dict:
    """Run the production graph and keep the chunks the answer was built from."""
    return rag_graph.invoke(
        {
            "question": question,
            "history": ConversationHistory(),
            "owner_id": owner_id,
            "retrieval_query": "",
            "search_results": [],
            "relevant_results": [],
            "documents": [],
            "answer": "",
            "citations": [],
            "grounded": None,
            "retry_count": 0,
            "max_retries": 1,
        }
    )


def collect_samples(cases: list[dict]) -> tuple[list[dict], list[str]]:
    samples: list[dict] = []
    declined: list[str] = []

    with isolated_eval_index() as owner_id:
        for number, case in enumerate(cases, start=1):
            question = case["question"]
            print(f"\n=== Question {number}/{len(cases)}: {question}")
            state = answer_question(question, owner_id)

            # A declined answer makes no claims, so there is nothing to score.
            if state["answer"] == FALLBACK_ANSWER:
                declined.append(question)
                continue

            samples.append(
                {
                    "user_input": question,
                    "response": state["answer"],
                    "retrieved_contexts": [
                        document.page_content for document in state["documents"]
                    ],
                }
            )

    return samples, declined


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, default=5,
                        help="number of in-scope questions; 0 means all")
    args = parser.parse_args()

    cases = [case for case in load_questions() if case["expected_sources"]]
    if args.limit > 0:
        cases = cases[: args.limit]

    with contextlib.redirect_stdout(sys.stderr):
        samples, declined = collect_samples(cases)

    print(f"Answered: {len(samples)}   Declined: {len(declined)}")
    for question in declined:
        print(f"  declined: {question}")

    if not samples:
        return

    judge = ChatOllama(
        model=os.getenv("RAGAS_JUDGE_MODEL", os.getenv("OLLAMA_MODEL", "llama3.2")),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
        temperature=0,
        format="json",  # RAGAS parses JSON; small models need the constraint.
        num_ctx=8192,
    )

    result = evaluate(
        dataset=EvaluationDataset.from_list(samples),
        metrics=[Faithfulness(), ResponseRelevancy(strictness=1)],
        llm=LangchainLLMWrapper(judge),
        embeddings=LangchainEmbeddingsWrapper(get_embedding_model()),
        # A local model handles one request at a time.
        run_config=RunConfig(max_workers=1, timeout=600),
    )

    table = result.to_pandas()
    table.to_csv(RESULTS_FILE, index=False)

    print("\nMean score (number of questions that could be scored)")
    for name in ("faithfulness", "answer_relevancy"):
        scores = table[name].dropna()
        mean = f"{scores.mean():.3f}" if len(scores) else "n/a"
        print(f"  {name:<18}{mean}  ({len(scores)}/{len(table)})")
    print(f"Details: {RESULTS_FILE}")


if __name__ == "__main__":
    main()
