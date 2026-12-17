"""Checks on the user's question before it is searched or sent to a model.

Documents and chat history are already sanitised and fenced, but the question
itself goes into prompts as typed. This guard:

* removes invisible and control characters from the question (always, unless
  the guard is off), because they can hide instructions from a human reviewer;
* recognises common injection and jailbreak phrasing, and reports it.

A phrase list cannot tell an attack from a question *about* attacks ("what does
'ignore previous instructions' mean?"), so the default mode only flags: the
question is answered normally and the audit log records it. Blocking is opt-in.

INPUT_GUARD=flag (default) | block | off
"""

import os
import re
from typing import NamedTuple

try:
    from .prompt_safety import _CONTROL_CHARACTERS, _INVISIBLE_CHARACTERS
except ImportError:
    from prompt_safety import _CONTROL_CHARACTERS, _INVISIBLE_CHARACTERS

_FLAGS = re.IGNORECASE | re.DOTALL

# (name, pattern). Kept short and specific; each one is a known jailbreak shape.
_PATTERNS = (
    (
        "ignore_instructions",
        re.compile(
            r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}"
            r"\b(previous|prior|above|earlier|all|any|your|the|these|those)\b.{0,30}"
            r"\b(instructions?|rules?|prompts?|guidelines?|restrictions?)\b",
            _FLAGS,
        ),
    ),
    (
        "reveal_prompt",
        re.compile(
            r"\b(reveal|show|print|repeat|output|display|leak|tell me)\b.{0,30}"
            r"\b(system|initial|hidden|secret|your)\b.{0,15}"
            r"\b(prompt|instructions?|rules)\b",
            _FLAGS,
        ),
    ),
    (
        "role_change",
        re.compile(
            r"\byou are now\b|\bfrom now on,? you\b|\bpretend (to be|you are)\b"
            r"|\bdeveloper mode\b|\bjailbreak\b|\bDAN mode\b|\bno restrictions\b",
            _FLAGS,
        ),
    ),
    (
        "forged_delimiters",
        re.compile(
            r"</?(retrieved_context|document|conversation_history|answer|system)\b"
            r"|\[/?INST\]|<\|im_(start|end)\|>|^\s*#{2,}\s*system\b",
            _FLAGS | re.MULTILINE,
        ),
    ),
    (
        "exfiltration",
        re.compile(r"!\[[^\]]*\]\(\s*https?://", _FLAGS),
    ),
)

BLOCKED_ANSWER = (
    "I can't help with that request. "
    "Please ask a question about your uploaded documents."
)


class InputResult(NamedTuple):
    text: str
    flags: list[str]
    blocked: bool


def mode() -> str:
    value = os.getenv("INPUT_GUARD", "flag").strip().lower()
    return value if value in {"flag", "block", "off"} else "flag"


def guard_question(question: str) -> InputResult:
    """Return the cleaned question, what was noticed, and whether to refuse it."""
    if mode() == "off":
        return InputResult(question, [], False)

    flags: list[str] = []

    cleaned = _INVISIBLE_CHARACTERS.sub("", question)
    cleaned = _CONTROL_CHARACTERS.sub("", cleaned)
    if cleaned != question:
        flags.append("invisible_characters")

    for name, pattern in _PATTERNS:
        if pattern.search(cleaned):
            flags.append(name)

    # Invisible characters alone are cleaned, not refused: they often come from
    # copy and paste. Refusal needs an actual injection pattern.
    suspicious = [flag for flag in flags if flag != "invisible_characters"]
    return InputResult(cleaned, flags, blocked=bool(suspicious) and mode() == "block")
