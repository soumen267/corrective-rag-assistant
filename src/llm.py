import os
from functools import lru_cache

from langchain_core.language_models.chat_models import BaseChatModel

DEFAULT_BEDROCK_MODEL_ID = "apac.amazon.nova-lite-v1:0"
DEFAULT_BEDROCK_REGION = "ap-southeast-2"


def get_llm_provider() -> str:
    """Return the configured LLM backend: 'ollama' (default) or 'bedrock'."""
    provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()

    if provider not in {"ollama", "bedrock"}:
        raise RuntimeError("LLM_PROVIDER must be 'ollama' or 'bedrock'.")

    return provider


def get_bedrock_region() -> str:
    return os.getenv("BEDROCK_REGION", DEFAULT_BEDROCK_REGION).strip()


def _model_names() -> tuple[str, str]:
    """Return (fast, large) model names for the configured provider.

    BEDROCK_MODEL_ID / OLLAMA_MODEL stay the default for both, so nothing
    changes unless a *_FAST_MODEL_ID / *_LARGE_MODEL_ID setting is added.
    """
    if get_llm_provider() == "bedrock":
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
    if get_llm_provider() == "bedrock":
        return _bedrock_llm(
            model_name,
            get_bedrock_region(),
            int(os.getenv("BEDROCK_MAX_TOKENS", "1024")),
            float(os.getenv("BEDROCK_TIMEOUT_SECONDS", "60")),
        )

    return _ollama_llm(
        model_name,
        os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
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
def _ollama_llm(model: str, base_url: str, timeout: float) -> BaseChatModel:
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=model,
        base_url=base_url,
        temperature=0,
        timeout=timeout,
    )
