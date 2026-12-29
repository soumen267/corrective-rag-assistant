import logging
import os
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
    is_abstention as shared_is_abstention,
)

from llm import cascade_active, get_fast_llm, get_llm, get_model_id
import input_guard
import output_guard
import progress
from prompt_safety import UNTRUSTED_DATA_RULES, wrap_untrusted
from query_rewriter import rewrite_query
from rag import format_context, retrieve_documents
from tracing import TokenTrace, tracing_enabled

logger = logging.getLogger(__name__)


def timed(name: str, node):
    """Log how long a graph node takes, to show where a question is slow."""

    def wrapper(state):
        progress.report(name)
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

    # What the output guard changed or blocked, for the audit log.
    guard_actions: list[str]

    # What the input guard noticed in the question, and whether it refused it.
    input_flags: list[str]
    blocked: bool


def rewrite_query_node(
    state: RAGState,
) -> dict:
    question = state["question"]
    history = state["history"]

    retrieval_query = rewrite_query(
        question=question,
        history=history,
    )

    # Question text is never logged, only whether the rewrite changed it.
    logger.info(
        "[REWRITE] changed=%s", retrieval_query.strip() != question.strip()
    )

    return {
        "retrieval_query": retrieval_query,
    }


def retrieve_node(
    state: RAGState,
) -> dict:
    retrieval_query = state[
        "retrieval_query"
    ]

    # The first attempt is the normal search; a retry searches wider.
    search_results = retrieve_documents(
        query=retrieval_query,
        owner_id=state["owner_id"],
        widen=state["retry_count"] > 0,
    )

    logger.info(
        "[RETRIEVAL] attempt=%d chunks=%d",
        state["retry_count"] + 1,
        len(search_results),
    )

    for index, (document, score) in enumerate(search_results, start=1):
        logger.debug(
            "[RETRIEVAL] rank=%d reranker_score=%.4f source=%s",
            index,
            score,
            document.metadata.get("source", "Unknown"),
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

    logger.info(
        "[CORRECTIVE REWRITE] retry=%d/%d changed=%s",
        new_retry_count,
        state["max_retries"],
        new_query.strip() != old_query.strip(),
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

    logger.info(
        "[GRADING] relevant=%d of=%d", len(relevant_results), len(search_results)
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
""".strip() + "\n\n" + UNTRUSTED_DATA_RULES + "\n\n" + output_guard.canary_instruction()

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

    logger.info("[GROUNDEDNESS] grounded=%s", grounded)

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
    logger.info("[ESCALATE] retrying the answer with the large model")
    return {"escalated": True}


def is_abstention(answer: str) -> bool:
    """True when the whole reply is the 'not enough information' sentence."""
    return shared_is_abstention(answer)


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


def output_guard_node(
    state: RAGState,
) -> dict:
    result = output_guard.guard_answer(
        state["answer"],
        state["documents"],
    )

    if result.blocked:
        # A leak of the prompt or of an app secret: nothing from this answer
        # may go out, including its sources.
        return {
            "answer": FALLBACK_ANSWER,
            "citations": [],
            "grounded": None,
            "guard_actions": result.actions,
        }

    if result.actions:
        return {
            "answer": result.text,
            "guard_actions": result.actions,
        }

    return {}


GREETINGS = {
    "hi",
    "hello",
    "hey",
    "good morning",
    "good afternoon",
    "good evening",
}

GREETING_ANSWER = "Hello! Ask me a question about your uploaded documents."


def input_guard_node(
    state: RAGState,
) -> dict:
    result = input_guard.guard_question(state["question"])

    update: dict = {
        "question": result.text,
        "input_flags": result.flags,
        "blocked": result.blocked,
    }

    if result.blocked:
        update["answer"] = input_guard.BLOCKED_ANSWER
        update["citations"] = []

    return update


def route_after_input(
    state: RAGState,
) -> str:
    if state.get("blocked"):
        return "end"

    return route_start(state)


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

    builder.add_node("input_guard", timed("input_guard", input_guard_node))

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

    builder.add_node("output_guard", timed("output_guard", output_guard_node))

    builder.add_edge(START, "input_guard")

    builder.add_conditional_edges(
        "input_guard",
        route_after_input,
        {
            "greeting": "greeting",
            "rewrite_query": "rewrite_query",
            "end": END,
        },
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
        "output_guard",
    )

    builder.add_edge(
        "output_guard",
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


DEFAULT_MAX_RETRIES = 1
MAX_RETRIES_LIMIT = 3


def get_max_retries() -> int:
    """Corrective retries allowed per question (RAG_MAX_RETRIES, default 1).

    Capped at 3 so a bad setting cannot turn one question into many LLM calls.
    """
    try:
        value = int(os.getenv("RAG_MAX_RETRIES", DEFAULT_MAX_RETRIES))
    except ValueError:
        return DEFAULT_MAX_RETRIES
    return min(max(value, 0), MAX_RETRIES_LIMIT)


def initial_state(
    question: str,
    history: ConversationHistory,
    owner_id: str,
) -> RAGState:
    """Starting state for one question. Shared by the app and the evaluation scripts."""
    return {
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
        "max_retries": get_max_retries(),
        "escalated": False,
        "guard_actions": [],
        "input_flags": [],
        "blocked": False,
    }


def run_graph(
    question: str,
    history: ConversationHistory,
    owner_id: str,
) -> RAGAnswer:
    trace = TokenTrace() if tracing_enabled() else None

    try:
        result = rag_graph.invoke(
            initial_state(question, history, owner_id),
            config={"callbacks": [trace]} if trace else None,
        )
    finally:
        # Also written when the question fails: those calls were still paid for.
        if trace:
            trace.log_summary(get_model_id())

    answer = result["answer"]

    if result.get("input_flags"):
        import audit

        logger.warning("[INPUT GUARD] %s", ", ".join(result["input_flags"]))
        audit.record_event(
            "input_blocked" if result.get("blocked") else "input_flagged",
            owner_id,
            detail=", ".join(result["input_flags"]),
            question=question,
        )

    if result.get("guard_actions"):
        logger.warning("[OUTPUT GUARD] %s", ", ".join(result["guard_actions"]))
        # Imported here so the graph does not need a database unless the guard acted.
        import audit

        audit.record_event(
            "output_guard", owner_id, detail=", ".join(result["guard_actions"])
        )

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
