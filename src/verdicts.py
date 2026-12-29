"""Optional structured (Pydantic) verdicts for the grader and groundedness check.

Off unless RAG_STRUCTURED_VERDICTS=on. When off, or when the model cannot give
a valid structured reply, the caller uses its one-word text reply instead.
"""

import logging
import os
from typing import TypeVar

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# The system prompts ask for one word; this replaces only that instruction.
FORMAT_NOTE = (
    "Give your verdict in the required structured format instead of as one word."
)


class RelevanceVerdict(BaseModel):
    """Whether a retrieved document helps answer the question."""

    relevant: bool = Field(
        description="True if the document contains information useful for the question."
    )


class GroundednessVerdict(BaseModel):
    """Whether the source text supports the claim."""

    supported: bool = Field(
        description="True only if the SOURCE supports every fact in the CLAIM."
    )


Verdict = TypeVar("Verdict", bound=BaseModel)


def structured_verdicts_enabled() -> bool:
    value = os.getenv("RAG_STRUCTURED_VERDICTS", "off").strip().lower()
    return value in {"1", "on", "true", "yes"}


def structured_verdict(
    llm: BaseChatModel, messages: list[BaseMessage], schema: type[Verdict]
) -> Verdict | None:
    """Return the model's verdict, or None when the caller should ask in text."""
    if not structured_verdicts_enabled():
        return None

    try:
        result = llm.with_structured_output(schema, include_raw=True).invoke(
            [*messages, HumanMessage(content=FORMAT_NOTE)]
        )
    except Exception as error:
        # The message may quote the prompt, so only the type is logged.
        logger.warning(
            "[VERDICT] %s failed (%s). Using the text reply.",
            schema.__name__,
            type(error).__name__,
        )
        return None

    parsed = result.get("parsed")
    if not isinstance(parsed, schema):
        logger.warning("[VERDICT] %s was invalid. Using the text reply.", schema.__name__)
        return None
    return parsed
