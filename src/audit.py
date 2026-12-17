"""Append-only audit log of security- and data-relevant actions.

Questions are stored only as a SHA-256 hash, never as text, so the log shows
that a question was asked (and with which model) without copying user content.
Writing the log must never break the request it describes, so failures are
logged and swallowed.
"""

import logging
from datetime import datetime, timezone
from hashlib import sha256

from sqlalchemy import BigInteger, DateTime, String
from sqlalchemy.orm import Mapped, mapped_column

try:
    from .database import Base, SessionLocal
except ImportError:
    from database import Base, SessionLocal

logger = logging.getLogger(__name__)


class AuditLog(Base):
    __tablename__ = "audit_log"

    id: Mapped[int] = mapped_column(
        BigInteger, primary_key=True, autoincrement=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime, nullable=False, index=True
    )
    username: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    action: Mapped[str] = mapped_column(String(40), nullable=False, index=True)
    detail: Mapped[str | None] = mapped_column(String(500), nullable=True)
    model_id: Mapped[str | None] = mapped_column(String(100), nullable=True)
    question_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)


def hash_text(text: str) -> str:
    return sha256(text.strip().encode("utf-8")).hexdigest()


def record_event(
    action: str,
    username: str,
    detail: str | None = None,
    model_id: str | None = None,
    question: str | None = None,
) -> None:
    """Write one audit row. Never raises."""
    try:
        with SessionLocal() as db:
            db.add(
                AuditLog(
                    created_at=datetime.now(timezone.utc).replace(tzinfo=None),
                    username=(username or "unknown")[:100],
                    action=action[:40],
                    detail=detail[:500] if detail else None,
                    model_id=model_id[:100] if model_id else None,
                    question_hash=hash_text(question) if question else None,
                )
            )
            db.commit()
    except Exception:
        logger.exception("Audit log write failed: action=%s", action)
