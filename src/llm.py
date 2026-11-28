import os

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


def get_llm() -> BaseChatModel:
    # Imports are local so only the selected backend is loaded.
    if get_llm_provider() == "bedrock":
        from botocore.config import Config
        from langchain_aws import ChatBedrockConverse

        # No access keys are passed: boto3 uses its standard credential
        # chain (an IAM role on EC2, an AWS CLI profile locally).
        return ChatBedrockConverse(
            model=os.getenv("BEDROCK_MODEL_ID", DEFAULT_BEDROCK_MODEL_ID),
            region_name=get_bedrock_region(),
            temperature=0,
            max_tokens=int(os.getenv("BEDROCK_MAX_TOKENS", "1024")),
            config=Config(
                connect_timeout=10,
                read_timeout=float(os.getenv("BEDROCK_TIMEOUT_SECONDS", "60")),
                retries={"max_attempts": 4, "mode": "adaptive"},
            ),
        )

    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "llama3.2"),
        base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
        temperature=0,
        timeout=float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "120")),
    )
