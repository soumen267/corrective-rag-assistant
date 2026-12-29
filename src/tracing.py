"""Optional local tracing of model calls: how many, how long, how many tokens.

Off unless RAG_TRACING=on. It writes log lines only, sends nothing anywhere and
never records question, document or answer text.
"""

import logging
import os
import threading
import time

from langchain_core.callbacks import BaseCallbackHandler

from request_context import get_request_id

logger = logging.getLogger(__name__)


def tracing_enabled() -> bool:
    return os.getenv("RAG_TRACING", "off").strip().lower() in {"1", "on", "true", "yes"}


class TokenTrace(BaseCallbackHandler):
    """Collects the model calls of one question."""

    def __init__(self) -> None:
        self._lock = threading.Lock()  # chunk grading calls run in parallel
        self._running: dict = {}  # run_id -> (graph node, start time)
        self.calls: list[dict] = []

    def on_chat_model_start(self, serialized, messages, *, run_id, metadata=None, **kwargs):
        node = (metadata or {}).get("langgraph_node", "unknown")
        with self._lock:
            self._running[run_id] = (node, time.perf_counter())

    def on_llm_end(self, response, *, run_id, **kwargs):
        usage = None
        if response.generations and response.generations[0]:
            message = getattr(response.generations[0][0], "message", None)
            usage = getattr(message, "usage_metadata", None)
        self._finish(run_id, usage)

    def on_llm_error(self, error, *, run_id, **kwargs):
        self._finish(run_id, None, failed=True)

    def _finish(self, run_id, usage, failed: bool = False) -> None:
        with self._lock:
            started = self._running.pop(run_id, None)
            if started is None:
                return
            node, start = started
            self.calls.append(
                {
                    "node": node,
                    "seconds": time.perf_counter() - start,
                    # None means the provider did not report token counts.
                    "input_tokens": usage.get("input_tokens") if usage else None,
                    "output_tokens": usage.get("output_tokens") if usage else None,
                    "failed": failed,
                }
            )

    def log_summary(self, model_id: str) -> None:
        """Write one line per graph node, then one total for the question."""
        request_id = get_request_id()
        nodes: dict[str, list[dict]] = {}
        for call in self.calls:
            nodes.setdefault(call["node"], []).append(call)

        for node, calls in nodes.items():
            logger.info(
                "[TRACE] request_id=%s node=%s calls=%d input_tokens=%d "
                "output_tokens=%d",
                request_id,
                node,
                len(calls),
                sum(call["input_tokens"] or 0 for call in calls),
                sum(call["output_tokens"] or 0 for call in calls),
            )

        logger.info(
            "[TRACE] request_id=%s model=%s llm_calls=%d input_tokens=%d "
            "output_tokens=%d llm_seconds=%.2f failed=%d without_usage=%d",
            request_id,
            model_id,
            len(self.calls),
            sum(call["input_tokens"] or 0 for call in self.calls),
            sum(call["output_tokens"] or 0 for call in self.calls),
            # Parallel calls overlap, so this can exceed the request time.
            sum(call["seconds"] for call in self.calls),
            sum(call["failed"] for call in self.calls),
            sum(call["input_tokens"] is None and not call["failed"] for call in self.calls),
        )
