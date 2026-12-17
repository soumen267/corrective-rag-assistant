"""Short-lived cache of answers to questions asked with no chat history.

The key holds the user, the normalised question, the model and a fingerprint of
that user's files, so a changed document or model can never serve a stale
answer, and one user's answer is never returned to another. Follow-up
questions depend on the conversation, so they are never cached.

The cache lives in process memory (the app runs one worker) and is lost on
restart. Set ANSWER_CACHE_TTL_SECONDS=0 to turn it off.
"""

import os
import re
import time
from collections import OrderedDict
from hashlib import sha256
from threading import Lock

import input_guard
import output_guard
from bm25_search import _directory_fingerprint
from knowledge_base import get_user_data_directory

DEFAULT_TTL_SECONDS = 3600
DEFAULT_MAX_ENTRIES = 256

_lock = Lock()
# key -> (expires_at, owner_id, value); ordered oldest to newest.
_entries: "OrderedDict[str, tuple[float, str, object]]" = OrderedDict()


def _ttl_seconds() -> float:
    try:
        return float(os.getenv("ANSWER_CACHE_TTL_SECONDS", DEFAULT_TTL_SECONDS))
    except ValueError:
        return DEFAULT_TTL_SECONDS


def _max_entries() -> int:
    try:
        return int(os.getenv("ANSWER_CACHE_MAX", DEFAULT_MAX_ENTRIES))
    except ValueError:
        return DEFAULT_MAX_ENTRIES


def enabled() -> bool:
    return _ttl_seconds() > 0


def normalize_question(question: str) -> str:
    text = re.sub(r"\s+", " ", question.strip().lower())
    return text.rstrip("?!. ")


def make_key(owner_id: str, question: str, model_id: str) -> str:
    fingerprint = _directory_fingerprint(get_user_data_directory(owner_id))
    # The guard settings change what a question returns (a refusal, a cleaned
    # answer), so a cached answer must not outlive a change to them.
    guards = f"{input_guard.mode()}|{output_guard.enabled()}"
    raw = "\x1f".join(
        [owner_id, normalize_question(question), model_id, guards, repr(fingerprint)]
    )
    return sha256(raw.encode("utf-8")).hexdigest()


def get(key: str):
    """Return the cached value, or None when missing or expired."""
    if not enabled():
        return None
    with _lock:
        entry = _entries.get(key)
        if entry is None:
            return None
        expires_at, _owner, value = entry
        if expires_at <= time.monotonic():
            del _entries[key]
            return None
        _entries.move_to_end(key)
        return value


def put(key: str, owner_id: str, value: object) -> None:
    if not enabled():
        return
    with _lock:
        _entries[key] = (time.monotonic() + _ttl_seconds(), owner_id, value)
        _entries.move_to_end(key)
        while len(_entries) > _max_entries():
            _entries.popitem(last=False)


def clear_owner(owner_id: str) -> None:
    """Drop every cached answer for one user."""
    with _lock:
        for key in [k for k, (_, owner, _) in _entries.items() if owner == owner_id]:
            del _entries[key]


def clear_all() -> None:
    with _lock:
        _entries.clear()
