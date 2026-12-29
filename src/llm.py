import logging
import os
import time
from functools import lru_cache
from urllib.request import urlopen

from langchain_core.language_models.chat_models import BaseChatModel

DEFAULT_BEDROCK_MODEL_ID = "apac.amazon.nova-lite-v1:0"
DEFAULT_BEDROCK_REGION = "ap-southeast-2"

# How long one "is Ollama running?" answer is reused, so that the many model
# calls of a question do not each probe the server.
OLLAMA_CHECK_SECONDS = 30

logger = logging.getLogger(__name__)

_ollama_checks: dict[str, tuple[float, bool]] = {}  # url -> (when, reachable)


def get_ollama_url() -> str:
    return os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")


def ollama_available() -> bool:
    """True when an Ollama server answers. It does not check for the model."""
    url = get_ollama_url()
    checked = _ollama_checks.get(url)
    if checked and time.monotonic() - checked[0] < OLLAMA_CHECK_SECONDS:
        return checked[1]

    try:
        with urlopen(f"{url}/api/tags", timeout=2):
            reachable = True
    except (OSError, ValueError):
        reachable = False
        logger.warning("[LLM] Ollama is not reachable.")

    _ollama_checks[url] = (time.monotonic(), reachable)
    return reachable


def get_llm_provider() -> str:
    """Return the LLM backend in use: 'ollama' (default), 'bedrock' or 'openai'.

    With LLM_FALLBACK=openai, OpenAI is used while Ollama is not reachable.
    It is opt-in because it sends questions and document text to OpenAI.
    """
    provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()

    if provider not in {"ollama", "bedrock", "openai"}:
        raise RuntimeError("LLM_PROVIDER must be 'ollama', 'bedrock' or 'openai'.")

    fallback = os.getenv("LLM_FALLBACK", "").strip().lower()
    if provider == "ollama" and fallback == "openai" and not ollama_available():
        return "openai"

    return provider


def get_bedrock_region() -> str:
    return os.getenv("BEDROCK_REGION", DEFAULT_BEDROCK_REGION).strip()


def _model_names() -> tuple[str, str]:
    """Return (fast, large) model names for the configured provider.

    BEDROCK_MODEL_ID / OLLAMA_MODEL stay the default for both, so nothing
    changes unless a *_FAST_MODEL_ID / *_LARGE_MODEL_ID setting is added.
    """
    provider = get_llm_provider()
    if provider == "openai":
        main = os.getenv("OPENAI_MODEL", "").strip()
        if not main:
            raise RuntimeError("Set OPENAI_MODEL to use OpenAI.")
        fast = os.getenv("OPENAI_FAST_MODEL", "").strip() or main
        large = os.getenv("OPENAI_LARGE_MODEL", "").strip() or main
    elif provider == "bedrock":
        main = os.getenv("BEDROCK_MODEL_ID", DEFAULT_BEDROCK_MODEL_ID).strip()
        fast = os.getenv("BEDROCK_FAST_MODEL_ID", "").strip() or main
        large = os.getenv("BEDROCK_LARGE_MODEL_ID", "").strip() or main
    else:
        main = os.getenv("OLLAMA_MODEL", "llama3.2").strip()
        fast = os.getenv("OLLAMA_FAST_MODEL", "").strip() or main
        large = os.getenv("OLLAMA_LARGE_MODEL", "").strip() or main
    return fast, large


def cascade_active() -> bool:
    """True when answers start on the fast model and may escalate to the large one."""
    if os.getenv("LLM_CASCADE", "on").strip().lower() in {"0", "off", "false", "no"}:
        return False
    fast, large = _model_names()
    return fast != large


def get_model_id() -> str:
    """Identify the configured model(s), e.g. 'ollama:llama3.2>qwen2.5:7b'."""
    fast, large = _model_names()
    prefix = get_llm_provider() + ":"
    if fast == large:
        return prefix + large
    return f"{prefix}{fast}>{large}"


def get_llm() -> BaseChatModel:
    """The large (default) model, used for answers."""
    return _llm_for(_model_names()[1])


def get_fast_llm() -> BaseChatModel:
    """The fast model, used for rewriting, grading and the groundedness check."""
    return _llm_for(_model_names()[0])


def _llm_for(model_name: str) -> BaseChatModel:
    # Clients are cached per settings, so a changed environment variable
    # still gives a fresh client but repeated calls reuse one.
    provider = get_llm_provider()
    if provider == "openai":
        return _openai_llm(
            model_name,
            int(os.getenv("OPENAI_MAX_TOKENS", "1024")),
            float(os.getenv("OPENAI_TIMEOUT_SECONDS", "60")),
        )

    if provider == "bedrock":
        return _bedrock_llm(
            model_name,
            get_bedrock_region(),
            int(os.getenv("BEDROCK_MAX_TOKENS", "1024")),
            float(os.getenv("BEDROCK_TIMEOUT_SECONDS", "60")),
        )

    return _ollama_llm(
        model_name,
        get_ollama_url(),
        float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "120")),
    )


@lru_cache(maxsize=4)
def _bedrock_llm(
    model_id: str, region: str, max_tokens: int, timeout: float
) -> BaseChatModel:
    # Imports are local so only the selected backend is loaded.
    from botocore.config import Config
    from langchain_aws import ChatBedrockConverse

    # No access keys are passed: boto3 uses its standard credential
    # chain (an IAM role on EC2, an AWS CLI profile locally).
    return ChatBedrockConverse(
        model=model_id,
        region_name=region,
        temperature=0,
        max_tokens=max_tokens,
        config=Config(
            connect_timeout=10,
            read_timeout=timeout,
            retries={"max_attempts": 4, "mode": "adaptive"},
        ),
    )


@lru_cache(maxsize=4)
def _openai_llm(model: str, max_tokens: int, timeout: float) -> BaseChatModel:
    from langchain_openai import ChatOpenAI

    # The key is read from OPENAI_API_KEY by the client itself.
    return ChatOpenAI(
        model=model,
        temperature=0,
        max_tokens=max_tokens,
        timeout=timeout,
        max_retries=2,
    )


@lru_cache(maxsize=4)
def _ollama_llm(model: str, base_url: str, timeout: float) -> BaseChatModel:
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=model,
        base_url=base_url,
        temperature=0,
        timeout=timeout,
    )
