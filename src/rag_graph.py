import logging
import re
import time
from typing import NamedTuple, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from citations import Citation, create_citations
from conversation import ConversationHistory
from corrective_rewriter import rewrite_for_retrieval
from document_grader import grade_documents
from groundedness import (
    block_ungrounded_answers,
    check_groundedness,
    groundedness_check_enabled,
)

from llm import cascade_active, get_fast_llm, get_llm
from prompt_safety import UNTRUSTED_DATA_RULES, wrap_untrusted
from query_rewriter import rewrite_query
from rag import format_context, retrieve_documents

logger = logging.getLogger(__name__)


def timed(name: str, node):
    """Log how long a graph node takes, to show where a question is slow."""

    def wrapper(state):
        start = time.perf_counter()
        try:
            return node(state)
        finally:
            logger.info(
                "[TIMING] node=%s seconds=%.2f",
                name,
                time.perf_counter() - start,
            )

    return wrapper


class RAGState(TypedDict):
    question: str
    history: ConversationHistory
    owner_id: str

    retrieval_query: str

    search_results: list[
        tuple[Document, float]
    ]

    relevant_results: list[
        tuple[Document, float]
    ]

    documents: list[Document]

    answer: str

    citations: list[Citation]

    # True/False after the groundedness check; None when no answer was
    # generated (fallback) or the check is disabled.
    grounded: bool | None

    retry_count: int
    max_retries: int

    # True once the answer was regenerated with the large model.
    escalated: bool


def rewrite_query_node(
    state: RAGState,
) -> dict:
    question = state["question"]
    history = state["history"]

    retrieval_query = rewrite_query(
        question=question,
        history=history,
    )

    print("\n[Graph: Query Rewrite]")
    print(f"Original: {question}")
    print(f"Search:   {retrieval_query}")

    return {
        "retrieval_query": retrieval_query,
    }


def retrieve_node(
    state: RAGState,
) -> dict:
    retrieval_query = state[
        "retrieval_query"
    ]

    search_results = retrieve_documents(
        query=retrieval_query,
        owner_id=state["owner_id"],
    )

    print("\n[Graph: Retrieval]")
    print(
        f"Attempt: "
        f"{state['retry_count'] + 1}"
    )

    if not search_results:
        print("No chunks retrieved.")

    for index, (
        document,
        score,
    ) in enumerate(
        search_results,
        start=1,
    ):
        source = document.metadata.get(
            "source",
            "Unknown",
        )

        print(
            f"{index}. "
            f"reranker_score={score:.4f} "
            f"source={source}"
        )

    return {
        "search_results": search_results,
    }

def corrective_rewrite_node(
    state: RAGState,
) -> dict:
    old_query = state[
        "retrieval_query"
    ]

    new_query = rewrite_for_retrieval(
        question=state["question"],
        previous_query=old_query,
    )

    new_retry_count = (
        state["retry_count"] + 1
    )

    print("\n[Graph: Corrective Rewrite]")
    print(f"Old: {old_query}")
    print(f"New: {new_query}")
    print(
        f"Retry: "
        f"{new_retry_count}/"
        f"{state['max_retries']}"
    )

    return {
        "retrieval_query": new_query,
        "retry_count": new_retry_count,
        "search_results": [],
        "relevant_results": [],
        "documents": [],
    }

def grade_documents_node(
    state: RAGState,
) -> dict:
    search_results = state[
        "search_results"
    ]

    if not search_results:
        return {
            "relevant_results": [],
            "documents": [],
        }

    relevant_results = grade_documents(
        question=state["retrieval_query"],
        search_results=search_results,
    )

    documents = [
        document
        for document, _score in relevant_results
    ]

    print(
        "\n[Graph: Grading] "
        f"{len(relevant_results)}/"
        f"{len(search_results)} relevant"
    )

    return {
        "relevant_results": relevant_results,
        "documents": documents,
    }

def route_after_grading(
    state: RAGState,
) -> str:
    if state["documents"]:
        return "generate"

    if (
        state["retry_count"]
        < state["max_retries"]
    ):
        return "rewrite"

    return "fallback"


FALLBACK_ANSWER = (
    "I don't have enough information "
    "in the provided documents."
)


def fallback_node(
    state: RAGState,
) -> dict:
    return {
        "answer": FALLBACK_ANSWER,
        "citations": [],
        "grounded": None,
    }


def generate_node(
    state: RAGState,
) -> dict:
    question = state["question"]
    history = state["history"]
    documents = state["documents"]

    context = format_context(
        documents
    )

    conversation = wrap_untrusted(
        "conversation_history",
        history.format_history(),
    )

    system_prompt = """
You are a precise document question-answering assistant.

IMPORTANT RULES:
1. Answer using ONLY the retrieved context.
2. Read the retrieved context carefully before answering.
3. If the context explicitly contains the requested value,
   return that exact value.
4. Never say information is missing when it is explicitly
   present in the context.
5. Do not unnecessarily paraphrase codes, IDs, names,
   email addresses, or numbers.
6. Do not invent information.
7. Cite the supporting context using [Source N].
8. If the requested information is genuinely absent,
   say:
   "I don't have enough information in the provided documents."

Keep answers short and direct.
""".strip() + "\n\n" + UNTRUSTED_DATA_RULES

    user_prompt = f"""
Conversation history:

{conversation}

Retrieved context:

{context}

Current question:

{question}
""".strip()

    # With two models configured, the first attempt uses the fast one and
    # a weak answer is retried once on the large one.
    use_fast = cascade_active() and not state.get("escalated", False)
    llm = get_fast_llm() if use_fast else get_llm()

    response = llm.invoke(
        [
            SystemMessage(
                content=system_prompt,
            ),
            HumanMessage(
                content=user_prompt,
            ),
        ]
    )

    answer = str(
        response.content
    ).strip()

    return {
        "answer": answer,
    }


def check_groundedness_node(
    state: RAGState,
) -> dict:
    if not groundedness_check_enabled():
        return {"grounded": None}

    grounded = check_groundedness(
        answer=state["answer"],
        documents=state["documents"],
    )

    print("\n[Graph: Groundedness]")
    print(f"grounded={grounded}")

    if not grounded and can_escalate(state):
        # Give the large model a chance before blocking or flagging.
        return {"grounded": False}

    if not grounded and block_ungrounded_answers():
        return {
            "answer": FALLBACK_ANSWER,
            "relevant_results": [],
            "grounded": False,
        }

    return {"grounded": grounded}


def can_escalate(state: RAGState) -> bool:
    return cascade_active() and not state.get("escalated", False)


def route_after_groundedness(
    state: RAGState,
) -> str:
    """Retry once on the large model when the fast model's answer is weak."""
    if not can_escalate(state) or not state["documents"]:
        return "citations"

    weak = state["grounded"] is False or is_abstention(state["answer"])
    return "escalate" if weak else "citations"


def escalate_node(
    state: RAGState,
) -> dict:
    print("\n[Graph: Escalate] retrying the answer with the large model")
    return {"escalated": True}


def is_abstention(answer: str) -> bool:
    """True when the whole reply is the 'not enough information' sentence."""
    text = re.sub(r"\[Source \d+\]", "", answer).replace("’", "'")
    return text.strip(" .\n").lower() == FALLBACK_ANSWER.rstrip(".").lower()


def citations_node(
    state: RAGState,
) -> dict:
    # The model sometimes declines and still adds [Source N]; an answer that
    # used nothing from the documents must not list sources.
    if is_abstention(state["answer"]):
        return {"answer": FALLBACK_ANSWER, "citations": []}

    citations = create_citations(
        state["relevant_results"]
    )

    return {
        "citations": citations,
    }


GREETINGS = {
    "hi",
    "hello",
    "hey",
    "good morning",
    "good afternoon",
    "good evening",
}

GREETING_ANSWER = "Hello! Ask me a question about your uploaded documents."


def route_start(
    state: RAGState,
) -> str:
    # Only a message that is nothing but a greeting skips retrieval.
    text = state["question"].strip().lower().rstrip("!.?, ")
    return "greeting" if text in GREETINGS else "rewrite_query"


def greeting_node(
    state: RAGState,
) -> dict:
    return {
        "answer": GREETING_ANSWER,
        "citations": [],
    }


def build_rag_graph():
    builder = StateGraph(RAGState)

    builder.add_node("greeting", timed("greeting", greeting_node))

    builder.add_node("rewrite_query", timed("rewrite_query", rewrite_query_node))

    builder.add_node("retrieve", timed("retrieve", retrieve_node))

    builder.add_node("grade_documents", timed("grade_documents", grade_documents_node))

    builder.add_node("corrective_rewrite", timed("corrective_rewrite", corrective_rewrite_node))

    builder.add_node("fallback", timed("fallback", fallback_node))

    builder.add_node("generate", timed("generate", generate_node))

    builder.add_node("check_groundedness", timed("check_groundedness", check_groundedness_node))

    builder.add_node("escalate", timed("escalate", escalate_node))

    builder.add_node("citations", timed("citations", citations_node))

    builder.add_conditional_edges(
        START,
        route_start,
        ["greeting", "rewrite_query"],
    )

    builder.add_edge(
        "greeting",
        END,
    )

    builder.add_edge(
        "rewrite_query",
        "retrieve",
    )

    builder.add_edge(
        "retrieve",
        "grade_documents",
    )

    builder.add_conditional_edges(
        "grade_documents",
        route_after_grading,
        {
            "generate": "generate",
            "rewrite": "corrective_rewrite",
            "fallback": "fallback",
        },
    )

    builder.add_edge(
        "corrective_rewrite",
        "retrieve",
    )

    builder.add_edge(
        "generate",
        "check_groundedness",
    )

    builder.add_conditional_edges(
        "check_groundedness",
        route_after_groundedness,
        {
            "escalate": "escalate",
            "citations": "citations",
        },
    )

    builder.add_edge(
        "escalate",
        "generate",
    )

    builder.add_edge(
        "citations",
        END,
    )

    builder.add_edge(
        "fallback",
        END,
    )

    return builder.compile()


rag_graph = build_rag_graph()


class RAGAnswer(NamedTuple):
    answer: str
    citations: list[Citation]
    grounded: bool | None


def run_graph(
    question: str,
    history: ConversationHistory,
    owner_id: str,
) -> RAGAnswer:
    initial_state: RAGState = {
        "question": question,
        "history": history,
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
        "escalated": False,
    }

    result = rag_graph.invoke(
        initial_state
    )

    answer = result["answer"]

    history.add_user_message(question)
    history.add_assistant_message(answer)

    return RAGAnswer(
        answer=answer,
        citations=result["citations"],
        grounded=result.get("grounded"),
    )


def ask_with_graph(
    question: str,
    history: ConversationHistory,
    owner_id: str,
) -> tuple[str, list[Citation]]:
    """Backward-compatible wrapper that drops the groundedness verdict."""
    result = run_graph(question, history, owner_id)
    return result.answer, result.citations
