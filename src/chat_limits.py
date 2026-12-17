"""Per-user limits on /chat: a short burst limit and a rolling daily cap.

Each question can cost several LLM calls (several dollars of Bedrock tokens add
up), so one account must not be able to run an unlimited number of them.
Limits are per process and reset on restart, like the login limit; the app runs
one worker. Set a limit to 0 to turn it off.
"""

import os
import time
from collections import deque
from threading import Lock

MINUTE_SECONDS = 60
DAY_SECONDS = 24 * 60 * 60

DEFAULT_PER_MINUTE = 10
DEFAULT_PER_DAY = 200

_lock = Lock()
_history: dict[str, deque[float]] = {}  # user -> timestamps of accepted requests (<= 24 h)
_last_audited: dict[str, float] = {}


def _now() -> float:
    return time.monotonic()


def _limit(name: str, default: int) -> int:
    try:
        return max(0, int(os.getenv(name, default)))
    except ValueError:
        return default


def check_and_record(username: str) -> tuple[str, int] | None:
    """Accept one request, or return (reason, retry_after_seconds) to reject it.

    Rejected requests are not counted, so waiting out the delay always works.
    """
    per_minute = _limit("CHAT_RATE_PER_MINUTE", DEFAULT_PER_MINUTE)
    per_day = _limit("CHAT_DAILY_LIMIT", DEFAULT_PER_DAY)
    if per_minute == 0 and per_day == 0:
        return None

    now = _now()
    with _lock:
        stamps = _history.setdefault(username, deque())
        while stamps and now - stamps[0] >= DAY_SECONDS:
            stamps.popleft()

        if per_day and len(stamps) >= per_day:
            # The oldest request leaves the 24 h window first.
            return "daily", max(1, int(DAY_SECONDS - (now - stamps[0])) + 1)

        if per_minute:
            recent = [t for t in stamps if now - t < MINUTE_SECONDS]
            if len(recent) >= per_minute:
                return "minute", max(1, int(MINUTE_SECONDS - (now - recent[0])) + 1)

        stamps.append(now)
        return None


def should_audit(username: str) -> bool:
    """Allow one audit row per user per minute, so a flood cannot fill the log."""
    now = _now()
    with _lock:
        if now - _last_audited.get(username, -MINUTE_SECONDS) < MINUTE_SECONDS:
            return False
        _last_audited[username] = now
        return True


def clear_all() -> None:
    with _lock:
        _history.clear()
        _last_audited.clear()
