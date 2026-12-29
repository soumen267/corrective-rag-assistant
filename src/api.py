import asyncio
import contextvars
import json
import os
import logging
import queue
import threading
import time
from hashlib import sha256
from pathlib import Path
from uuid import uuid4
from datetime import datetime, timezone

from sqlalchemy import delete, select
from auth_routes import router as auth_router
from auth import get_current_user
from fastapi import Depends
from fastapi.responses import StreamingResponse
from database import Base, engine, SessionLocal
import user_models
import chat_models
import document_models
import feedback_models
import audit
import answer_cache
import request_context
import chat_limits
import progress
from rag_graph import RAGAnswer
import shutil
from llm import get_model_id
from contextlib import asynccontextmanager
from fastapi import (
    FastAPI,
    File,
    HTTPException,
    UploadFile,
)
from pydantic import BaseModel, Field

from conversation import ConversationHistory
from bm25_search import clear_bm25_cache
from vector_store import get_vector_store
from knowledge_base import (
    delete_file_from_index,
    get_user_data_directory,
    index_file,
    list_knowledge_files,
)
from load_documents import SUPPORTED_EXTENSIONS
from rag_graph import run_graph

from fastapi.middleware.cors import CORSMiddleware

# Show the app's own INFO logs (for example [TIMING] lines) next to uvicorn's.
# No effect when a handler is already configured (pytest, other launchers).
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)

logger = logging.getLogger(__name__)

MAX_UPLOAD_SIZE = 10 * 1024 * 1024  # 10 MB
UPLOAD_CHUNK_SIZE = 1024 * 1024     # 1 MB

DEFAULT_CORS_ORIGINS = "http://127.0.0.1:5500,http://localhost:5500"


def get_cors_origins() -> list[str]:
    """Allowed browser origins from CORS_ALLOW_ORIGINS (comma-separated)."""
    raw = os.getenv("CORS_ALLOW_ORIGINS", DEFAULT_CORS_ORIGINS)
    origins = [origin.strip() for origin in raw.split(",") if origin.strip()]

    # Credentials are allowed, so a wildcard origin would be unsafe.
    if "*" in origins:
        raise RuntimeError(
            "CORS_ALLOW_ORIGINS must list explicit origins, not '*'."
        )

    return origins


def utc_now() -> datetime:
    """Current UTC time as a naive datetime, matching the DateTime columns."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def validate_upload_content(file_path: Path, extension: str) -> None:
    """Validate basic file signatures/content after bounded upload."""
    if extension == ".pdf":
        with file_path.open("rb") as uploaded:
            header = uploaded.read(8)
        if not header.startswith(b"%PDF-"):
            raise HTTPException(
                status_code=400,
                detail="The uploaded file is not a valid PDF.",
            )
        return

    # TXT and Markdown are text formats. Reject binary-looking or
    # non-UTF-8 files before passing them to document loaders.
    try:
        content = file_path.read_bytes()
        if b"\x00" in content:
            raise ValueError("Binary content detected.")
        content.decode("utf-8-sig")
    except (UnicodeDecodeError, ValueError, OSError) as exception:
        raise HTTPException(
            status_code=400,
            detail="The uploaded text file must contain valid UTF-8 text.",
        ) from exception



def warm_up_models() -> None:
    """Load the embedding model and reranker; never block startup on failure."""
    try:
        from embeddings import get_embedding_model
        from reranker import get_reranker

        get_embedding_model()
        get_reranker()
    except Exception:
        logging.getLogger(__name__).exception("Model warm-up failed")


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)
    # Load models now so the first user question is not slow.
    await asyncio.to_thread(warm_up_models)
    yield


app = FastAPI(lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(auth_router)


@app.middleware("http")
async def log_request_timing(request, call_next):
    """Give each request an ID and log its total time. Never logs the body."""
    request_id = uuid4().hex[:12]
    request_context.request_id_var.set(request_id)
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["X-Request-ID"] = request_id
        return response
    finally:
        logger.info(
            "[REQUEST] id=%s method=%s path=%s status=%s seconds=%.2f",
            request_id,
            request.method,
            request.url.path,
            status,
            time.perf_counter() - start,
        )


@app.middleware("http")
async def add_security_headers(request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault("Cache-Control", "no-store")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    return response
# ---------------------------------------------------------
# Request / Response Models
# ---------------------------------------------------------


class ChatRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=2000,
    )
    session_id: str | None = None


class CitationResponse(BaseModel):
    source: str
    file_name: str
    file_type: str
    page: int | None
    chunk_id: str
    relevance_score: float
    excerpt: str


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    sources: list[CitationResponse]
    # True/False from the post-generation check; null when no answer was
    # generated from documents or the check is disabled.
    grounded: bool | None = None
    # Id of the saved answer, used to attach feedback to it.
    message_id: int | None = None


class ClearSessionResponse(BaseModel):
    session_id: str
    message: str


class DocumentUploadResponse(BaseModel):
    file_name: str
    source: str
    chunks_indexed: int
    message: str


class DocumentListResponse(BaseModel):
    documents: list[str]
    # stored path -> the file name the user uploaded
    names: dict[str, str] = {}


class DocumentDeleteResponse(BaseModel):
    source: str
    message: str


# ---------------------------------------------------------
# Persistent Session Management
# ---------------------------------------------------------


def get_or_create_session(
    session_id: str | None,
    owner: str,
) -> tuple[str, ConversationHistory]:
    """Load an owned session from MySQL or create a new one."""
    with SessionLocal() as db:
        if session_id:
            db_session = db.scalar(
                select(chat_models.ChatSession).where(
                    chat_models.ChatSession.session_id == session_id,
                    chat_models.ChatSession.owner_username == owner,
                )
            )

            # Use the same response for missing and foreign sessions.
            if db_session is None:
                raise HTTPException(
                    status_code=404,
                    detail="Session not found.",
                )

            stored_messages = db.scalars(
                select(chat_models.ChatMessage)
                .where(chat_models.ChatMessage.session_id == session_id)
                .order_by(chat_models.ChatMessage.id.desc())
                .limit(10)
            ).all()

            history = ConversationHistory(max_messages=10)

            # The query is newest-first; restore chronological order.
            for message in reversed(stored_messages):
                if message.role == "user":
                    history.add_user_message(message.content)
                elif message.role == "assistant":
                    history.add_assistant_message(message.content)

            return session_id, history

        new_session_id = str(uuid4())

        db.add(
            chat_models.ChatSession(
                session_id=new_session_id,
                owner_username=owner,
            )
        )
        db.commit()

        return new_session_id, ConversationHistory(max_messages=10)


def save_chat_exchange(
    session_id: str,
    owner: str,
    question: str,
    answer: str,
) -> int:
    """Persist one completed user/assistant exchange; return the answer's id."""
    with SessionLocal() as db:
        db_session = db.scalar(
            select(chat_models.ChatSession).where(
                chat_models.ChatSession.session_id == session_id,
                chat_models.ChatSession.owner_username == owner,
            )
        )

        if db_session is None:
            raise HTTPException(
                status_code=404,
                detail="Session not found.",
            )

        user_message = chat_models.ChatMessage(
            session_id=session_id,
            role="user",
            content=question,
        )
        assistant_message = chat_models.ChatMessage(
            session_id=session_id,
            role="assistant",
            content=answer,
        )
        # Added in order so the user message gets the lower id.
        db.add(user_message)
        db.flush()
        db.add(assistant_message)

        db_session.updated_at = utc_now()
        db.commit()
        return int(assistant_message.id)


# ---------------------------------------------------------
# Health
# ---------------------------------------------------------


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness endpoint: confirms the API process is responding."""
    return {"status": "ok"}


@app.get("/health/ready")
def readiness() -> dict[str, object]:
    """Dependency readiness check. Does not expose credentials or internals."""
    checks: dict[str, str] = {}
    try:
        from database import check_database_connection
        check_database_connection()
        checks["database"] = "ok"
    except Exception:
        logger.exception("Readiness check: database unavailable")
        checks["database"] = "error"

    try:
        from search import get_vector_store
        get_vector_store()._collection.count()
        checks["chroma"] = "ok"
    except Exception:
        logger.exception("Readiness check: Chroma unavailable")
        checks["chroma"] = "error"

    llm_check = "llm"
    try:
        from llm import get_llm_provider
        llm_check = get_llm_provider()

        if llm_check == "bedrock":
            # Only confirms that AWS credentials can be found. It does not
            # call the model, so readiness checks never cost tokens.
            import boto3
            if boto3.Session().get_credentials() is None:
                raise RuntimeError("No AWS credentials found.")
        elif llm_check == "openai":
            # Only confirms the settings exist. It does not call the model.
            if not os.getenv("OPENAI_API_KEY") or not os.getenv("OPENAI_MODEL"):
                raise RuntimeError("OpenAI is not configured.")
        else:
            import json
            from urllib.request import urlopen
            ollama_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
            with urlopen(f"{ollama_url}/api/tags", timeout=3) as response:
                json.load(response)

        checks[llm_check] = "ok"
    except Exception:
        logger.warning("Readiness check: LLM backend unavailable")
        checks[llm_check] = "error"

    ready = all(value == "ok" for value in checks.values())
    if not ready:
        raise HTTPException(status_code=503, detail={"status": "not_ready", "checks": checks})
    return {"status": "ready", "checks": checks}


# ---------------------------------------------------------
# Chat
# ---------------------------------------------------------


@app.post(
    "/chat",
    response_model=ChatResponse,
)
def chat(
    request: ChatRequest,
    current_user: str = Depends(get_current_user),
) -> ChatResponse:
    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=422,
            detail="Question cannot be empty.",
        )

    rejected = chat_limits.check_and_record(current_user)
    if rejected is not None:
        reason, retry_after = rejected
        if chat_limits.should_audit(current_user):
            audit.record_event(
                "chat_rate_limited", current_user, detail=f"limit={reason}"
            )
        raise HTTPException(
            status_code=429,
            detail=(
                "Daily question limit reached. Please try again later."
                if reason == "daily"
                else "Too many questions in a short time. Please wait a moment."
            ),
            headers={"Retry-After": str(retry_after)},
        )

    chat_started = time.perf_counter()

    try:
        session_id, history = get_or_create_session(
            request.session_id,
            current_user,
        )

        # Only a question with no chat history is cached: a follow-up's
        # meaning depends on the conversation.
        cache_key = None
        cached = None
        if answer_cache.enabled() and not history.get_messages():
            cache_key = answer_cache.make_key(
                current_user, question, get_model_id()
            )
            cached = answer_cache.get(cache_key)

        if cached is not None:
            answer, citations, grounded = cached
        else:
            answer, citations, grounded = run_graph(
                question=question,
                history=history,
                owner_id=current_user,
            )
            # A failed groundedness check is not worth repeating.
            if cache_key is not None and grounded is not False:
                answer_cache.put(
                    cache_key,
                    current_user,
                    RAGAnswer(answer, citations, grounded),
                )

        # Save only the newly completed exchange. Older messages remain
        # in MySQL, while only the latest 10 are loaded into RAG context.
        message_id = save_chat_exchange(
            session_id=session_id,
            owner=current_user,
            question=question,
            answer=answer,
        )

    except HTTPException:
        raise

    except Exception as exception:
        logger.exception("Chat request failed")

        raise HTTPException(
            status_code=500,
            detail="Unable to process the question.",
        ) from exception

    audit.record_event(
        "chat",
        current_user,
        detail=(
            f"grounded={grounded} sources={len(citations)}"
            f"{' cached=True' if cached is not None else ''}"
            f" seconds={time.perf_counter() - chat_started:.2f}"
            f" request_id={request_context.get_request_id()}"
        ),
        model_id=get_model_id(),
        question=question,
    )

    # Documents indexed before display names were stored carry the internal
    # file name; the registry knows the name the user uploaded.
    with SessionLocal() as db:
        uploaded_names = {
            record.stored_path: record.original_filename
            for record in db.scalars(
                select(document_models.UserDocument).where(
                    document_models.UserDocument.owner_username == current_user
                )
            ).all()
        }

    citation_responses = [
        CitationResponse(
            source=citation.source,
            file_name=uploaded_names.get(citation.source, citation.file_name),
            file_type=citation.file_type,
            page=citation.page,
            chunk_id=citation.chunk_id,
            relevance_score=citation.relevance_score,
            excerpt=citation.excerpt,
        )
        for citation in citations
    ]

    return ChatResponse(
        session_id=session_id,
        answer=answer,
        sources=citation_responses,
        grounded=grounded,
        message_id=message_id,
    )


@app.post("/chat/stream")
def chat_stream(
    request: ChatRequest,
    current_user: str = Depends(get_current_user),
) -> StreamingResponse:
    """Like /chat, but reports each step while the answer is prepared.

    The reply is one JSON object per line: "status" lines, then one "result" or
    "error" line. The answer is sent whole, after the groundedness check and
    output guard, never word by word.
    """
    events: queue.Queue = queue.Queue()

    def work() -> None:
        progress.listener.set(
            lambda message: events.put({"type": "status", "message": message})
        )
        try:
            response = chat(request, current_user)
            events.put({"type": "result", "data": response.model_dump(mode="json")})
        except HTTPException as error:
            events.put(error)
        except Exception:
            logger.exception("Streamed chat request failed")
            events.put(HTTPException(500, "Unable to process the question."))

    # The copied context keeps the request ID in the worker's logs. The worker
    # finishes and saves the exchange even if the client disconnects.
    threading.Thread(target=contextvars.copy_context().run, args=(work,)).start()

    # A request refused before any step keeps its real status code.
    first = events.get()
    if isinstance(first, HTTPException):
        raise first

    def lines():
        event = first
        while True:
            if isinstance(event, HTTPException):
                event = {"type": "error", "detail": event.detail}
            yield json.dumps(event) + "\n"
            if event["type"] != "status":
                return
            event = events.get()

    return StreamingResponse(
        lines(),
        media_type="application/x-ndjson",
        # Stops a proxy such as Nginx from holding the lines back.
        headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"},
    )


# ---------------------------------------------------------
# Feedback
# ---------------------------------------------------------


class FeedbackRequest(BaseModel):
    message_id: int
    rating: str = Field(pattern="^(up|down)$")
    comment: str | None = Field(default=None, max_length=500)


@app.post("/feedback")
def submit_feedback(
    request: FeedbackRequest,
    current_user: str = Depends(get_current_user),
) -> dict:
    """Record a thumbs up/down on one of the caller's own answers."""
    with SessionLocal() as db:
        message = db.get(chat_models.ChatMessage, request.message_id)
        owner_session = (
            db.scalar(
                select(chat_models.ChatSession).where(
                    chat_models.ChatSession.session_id == message.session_id,
                    chat_models.ChatSession.owner_username == current_user,
                )
            )
            if message is not None and message.role == "assistant"
            else None
        )

        # A foreign or missing message gets the same answer, so ids can't be probed.
        if owner_session is None:
            raise HTTPException(status_code=404, detail="Answer not found.")

        existing = db.scalar(
            select(feedback_models.AnswerFeedback).where(
                feedback_models.AnswerFeedback.username == current_user,
                feedback_models.AnswerFeedback.message_id == request.message_id,
            )
        )
        if existing is None:
            db.add(
                feedback_models.AnswerFeedback(
                    username=current_user,
                    session_id=message.session_id,
                    message_id=request.message_id,
                    rating=request.rating,
                    comment=request.comment,
                )
            )
        else:
            existing.rating = request.rating
            existing.comment = request.comment
        db.commit()

    if request.rating == "down":
        # A bad answer must not be served again from the cache.
        answer_cache.clear_owner(current_user)

    audit.record_event(
        "feedback", current_user, detail=f"message={request.message_id} {request.rating}"
    )
    return {"message": "Thank you for the feedback."}


# ---------------------------------------------------------
# Sessions
# ---------------------------------------------------------


@app.delete(
    "/sessions/{session_id}",
    response_model=ClearSessionResponse,
)
def clear_session(
    session_id: str,
    current_user: str = Depends(get_current_user),
) -> ClearSessionResponse:
    with SessionLocal() as db:
        db_session = db.scalar(
            select(chat_models.ChatSession).where(
                chat_models.ChatSession.session_id == session_id,
                chat_models.ChatSession.owner_username == current_user,
            )
        )

        if db_session is None:
            raise HTTPException(
                status_code=404,
                detail="Session not found.",
            )

        # Preserve the session record, but permanently clear its messages.
        db.execute(
            delete(chat_models.ChatMessage).where(
                chat_models.ChatMessage.session_id == session_id
            )
        )
        db_session.updated_at = utc_now()
        db.commit()

    audit.record_event("session_clear", current_user, detail=f"session={session_id}")

    return ClearSessionResponse(
        session_id=session_id,
        message="Conversation history cleared.",
    )


# ---------------------------------------------------------
# Account data
# ---------------------------------------------------------


@app.delete("/account/data")
def delete_my_data(
    confirm: bool = False,
    current_user: str = Depends(get_current_user),
) -> dict:
    """Delete all of the caller's documents, indexes, chats and feedback.

    The login account and the audit log are kept; the audit log records that
    this deletion happened.
    """
    if not confirm:
        raise HTTPException(
            status_code=400,
            detail="Pass confirm=true to delete all of your data.",
        )

    try:
        # Index first: if it fails nothing else has been removed yet.
        get_vector_store().delete(where={"owner_id": str(current_user)})
        clear_bm25_cache(current_user)
        answer_cache.clear_owner(current_user)

        user_directory = get_user_data_directory(current_user)
        if user_directory.exists():
            shutil.rmtree(user_directory)

        with SessionLocal() as db:
            session_ids = db.scalars(
                select(chat_models.ChatSession.session_id).where(
                    chat_models.ChatSession.owner_username == current_user
                )
            ).all()
            if session_ids:
                db.execute(
                    delete(chat_models.ChatMessage).where(
                        chat_models.ChatMessage.session_id.in_(session_ids)
                    )
                )
            db.execute(
                delete(chat_models.ChatSession).where(
                    chat_models.ChatSession.owner_username == current_user
                )
            )
            db.execute(
                delete(document_models.UserDocument).where(
                    document_models.UserDocument.owner_username == current_user
                )
            )
            db.execute(
                delete(feedback_models.AnswerFeedback).where(
                    feedback_models.AnswerFeedback.username == current_user
                )
            )
            db.commit()
    except Exception as exception:
        logger.exception("Account data deletion failed")
        raise HTTPException(
            status_code=500,
            detail="Unable to delete your data.",
        ) from exception

    audit.record_event("data_delete", current_user)
    return {"message": "All of your documents, chats and feedback were deleted."}


# ---------------------------------------------------------
# Documents
# ---------------------------------------------------------


@app.post(
    "/documents",
    response_model=DocumentUploadResponse,
)
def upload_document(
    file: UploadFile = File(...),
    current_user: str = Depends(get_current_user),
) -> DocumentUploadResponse:
    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="File name is required.",
        )

    # Normalize the filename and prevent path traversal.
    original_name = file.filename.replace("\\", "/")
    safe_name = Path(original_name).name

    if not safe_name or safe_name in {".", ".."}:
        raise HTTPException(
            status_code=400,
            detail="Invalid file name.",
        )

    if len(safe_name) > 255:
        raise HTTPException(
            status_code=400,
            detail="File name must be 255 characters or fewer.",
        )

    extension = Path(safe_name).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Allowed: .txt, .md, .pdf",
        )

    user_directory = get_user_data_directory(current_user)
    user_directory.mkdir(parents=True, exist_ok=True)

    # A temporary unique path prevents overwriting the current version.
    stored_name = f"{uuid4().hex}{extension}"
    destination = user_directory / stored_name

    total_bytes = 0
    indexing_succeeded = False
    file_hash = None

    try:
        with destination.open("xb") as buffer:
            while True:
                chunk = file.file.read(UPLOAD_CHUNK_SIZE)

                if not chunk:
                    break

                total_bytes += len(chunk)

                if total_bytes > MAX_UPLOAD_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="File exceeds the 10 MB upload limit.",
                    )

                buffer.write(chunk)

        validate_upload_content(destination, extension)

        # Hash the completed upload. Files are capped at 10 MB.
        file_hash = sha256(destination.read_bytes()).hexdigest()

        with SessionLocal() as db:
            existing_query = (
                select(document_models.UserDocument)
                .where(
                    document_models.UserDocument.owner_username == current_user,
                    document_models.UserDocument.original_filename == safe_name,
                )
                .execution_options(populate_existing=True)
            )
            existing_document = db.scalar(existing_query)
            # End the read transaction so no connection is held while the
            # document is indexed, which can take a minute.
            db.commit()

            # Identical content: retain the existing index and stored file.
            # A record whose file is gone is stale, so index the upload again.
            if (
                existing_document is not None
                and existing_document.file_hash == file_hash
                and Path(existing_document.stored_path).is_file()
            ):
                existing_source = existing_document.stored_path
                destination.unlink(missing_ok=True)

                audit.record_event(
                    "document_upload", current_user, detail=f"{safe_name} unchanged"
                )
                return DocumentUploadResponse(
                    file_name=safe_name,
                    source=existing_source,
                    chunks_indexed=0,
                    message="Document is unchanged. Existing index was retained.",
                )

            # Index the new version before removing the previous version.
            chunks_indexed = index_file(
                destination,
                owner_id=current_user,
                display_name=safe_name,
            )
            clear_bm25_cache(current_user)

            if chunks_indexed <= 0:
                raise RuntimeError("No document chunks were indexed.")

            indexing_succeeded = True

            # Read the record again: it may have changed during indexing.
            existing_document = db.scalar(existing_query)

            if existing_document is None:
                db.add(
                    document_models.UserDocument(
                        owner_username=current_user,
                        original_filename=safe_name,
                        stored_path=destination.as_posix(),
                        file_hash=file_hash,
                        version=1,
                    )
                )
                version_message = "Document indexed successfully."
            else:
                old_path = Path(existing_document.stored_path)

                existing_document.stored_path = destination.as_posix()
                existing_document.file_hash = file_hash
                existing_document.version += 1
                version_message = (
                    f"Document updated successfully. Version: "
                    f"{existing_document.version}."
                )

            # Commit the registry first. The new index already exists, so a
            # failed DB commit leaves the old version intact.
            db.commit()

            if existing_document is not None:
                # Clean up the previous index only after the registry points
                # to the new version. A cleanup failure leaves stale vectors,
                # but does not make the new document unavailable.
                try:
                    delete_file_from_index(old_path, owner_id=current_user)
                except Exception:
                    logger.exception(
                        "New version is active, but old Chroma chunks remain: %s",
                        old_path,
                    )

                try:
                    if old_path.exists():
                        old_path.unlink()
                except OSError:
                    logger.exception(
                        "New document version indexed, but old file cleanup failed: %s",
                        old_path,
                    )

        audit.record_event(
            "document_upload",
            current_user,
            detail=f"{safe_name} chunks={chunks_indexed}",
        )

        return DocumentUploadResponse(
            file_name=safe_name,
            source=destination.as_posix(),
            chunks_indexed=chunks_indexed,
            message=version_message,
        )

    except HTTPException:
        # Oversized or invalid uploads must not leave a partial file behind.
        try:
            destination.unlink(missing_ok=True)
        except OSError:
            logger.exception("Rejected upload cleanup failed")
        raise

    except Exception as exception:
        logger.exception("Document upload/indexing failed")

        # Best-effort cleanup of the newly uploaded source and its chunks.
        try:
            delete_file_from_index(destination, owner_id=current_user)
        except Exception:
            logger.exception("New document index cleanup failed")

        try:
            if destination.exists():
                destination.unlink()
        except OSError:
            logger.exception("New uploaded file cleanup failed")

        raise HTTPException(
            status_code=500,
            detail="Unable to upload and index document.",
        ) from exception

    finally:
        file.file.close()


@app.get(
    "/documents",
    response_model=DocumentListResponse,
)
def get_documents(current_user: str = Depends(get_current_user),) -> DocumentListResponse:
    with SessionLocal() as db:
        records = db.scalars(
            select(document_models.UserDocument).where(
                document_models.UserDocument.owner_username == current_user
            )
        ).all()
        names = {record.stored_path: record.original_filename for record in records}

    return DocumentListResponse(
        documents=list_knowledge_files(owner_id=current_user),
        names=names,
    )



@app.delete(
    "/documents",
    response_model=DocumentDeleteResponse,
)
def delete_document(
    source: str,
    current_user: str = Depends(get_current_user),
) -> DocumentDeleteResponse:
    # Resolve this user's private knowledge directory.
    user_directory = get_user_data_directory(current_user)
    data_directory = user_directory.resolve()

    # Resolve the requested path safely.
    try:
        requested_path = Path(source).resolve(strict=True)
    except (OSError, RuntimeError, ValueError) as exception:
        raise HTTPException(
            status_code=400,
            detail="Invalid document path.",
        ) from exception

    # Only allow files directly inside DATA_DIRECTORY.
    if requested_path.parent != data_directory:
        raise HTTPException(
            status_code=400,
            detail="Document must be directly inside the knowledge directory.",
        )

    if not requested_path.is_file():
        raise HTTPException(
            status_code=400,
            detail="Source is not a regular file.",
        )

    if requested_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported document type.",
        )

    # Resolved (absolute) paths are only for the safety checks above. Chroma
    # and the registry store the path in the form built at upload time.
    stored_path = user_directory / requested_path.name

    try:
        # Remove indexed chunks before deleting the physical file.
        delete_file_from_index(stored_path, owner_id=current_user)
        clear_bm25_cache(current_user)
        requested_path.unlink()

        with SessionLocal() as db:
            document_record = db.scalar(
                select(document_models.UserDocument).where(
                    document_models.UserDocument.owner_username == current_user,
                    document_models.UserDocument.stored_path == stored_path.as_posix(),
                )
            )
            if document_record is not None:
                db.delete(document_record)
                db.commit()

    except Exception as exception:
        logger.exception("Document deletion failed")

        raise HTTPException(
            status_code=500,
            detail="Unable to delete document.",
        ) from exception

    audit.record_event(
        "document_delete", current_user, detail=requested_path.name
    )

    return DocumentDeleteResponse(
        source=stored_path.as_posix(),
        message="Document deleted successfully.",
    )
