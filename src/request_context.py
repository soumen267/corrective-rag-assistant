"""Per-request trace ID, shared between the HTTP middleware, logs and audit rows."""

from contextvars import ContextVar

request_id_var: ContextVar[str] = ContextVar("request_id", default="-")


def get_request_id() -> str:
    return request_id_var.get()
