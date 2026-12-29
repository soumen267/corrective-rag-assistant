"""Tells a waiting client which workflow step is running.

Only fixed step descriptions are sent, never question or document text.
"""

from contextvars import ContextVar
from typing import Callable

# Set for the one request that wants progress; None for everyone else.
listener: ContextVar[Callable[[str], None] | None] = ContextVar(
    "progress_listener", default=None
)

# Steps the user would notice. Instant steps are left out.
STEP_MESSAGES = {
    "rewrite_query": "Understanding your question...",
    "retrieve": "Searching your documents...",
    "grade_documents": "Checking which passages are relevant...",
    "corrective_rewrite": "Nothing useful yet, searching again...",
    "generate": "Writing the answer...",
    "check_groundedness": "Checking the answer against your documents...",
    "escalate": "Improving the answer...",
}


def report(step: str) -> None:
    send = listener.get()
    message = STEP_MESSAGES.get(step)
    if send and message:
        send(message)
