import pytest
from langchain_core.messages import HumanMessage, SystemMessage

import llm


class FakeBedrockClient:
    """Stands in for the boto3 bedrock-runtime client."""

    def __init__(self):
        self.request = None

    def converse(self, **kwargs):
        self.request = kwargs
        return {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [{"text": "relevant"}],
                }
            },
            "stopReason": "end_turn",
            "usage": {"inputTokens": 5, "outputTokens": 1, "totalTokens": 6},
            "metrics": {"latencyMs": 1},
        }


@pytest.fixture
def bedrock_env(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "bedrock")
    monkeypatch.delenv("BEDROCK_MODEL_ID", raising=False)
    monkeypatch.delenv("BEDROCK_REGION", raising=False)
    # Fake values: the tests never contact AWS.
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")


def test_ollama_is_the_default(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)

    assert type(llm.get_llm()).__name__ == "ChatOllama"


def test_unknown_provider_is_refused(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "other")

    with pytest.raises(RuntimeError):
        llm.get_llm()


def test_bedrock_uses_the_defaults(bedrock_env):
    model = llm.get_llm()

    assert model.model_id == llm.DEFAULT_BEDROCK_MODEL_ID
    assert model.region_name == llm.DEFAULT_BEDROCK_REGION


def test_bedrock_returns_plain_text_content(bedrock_env):
    model = llm.get_llm()
    fake = FakeBedrockClient()
    model.client = fake

    response = model.invoke(
        [SystemMessage(content="grade"), HumanMessage(content="document")]
    )

    # The pipeline reads str(response.content).
    assert response.content == "relevant"
    assert fake.request["inferenceConfig"]["temperature"] == 0
    assert fake.request["inferenceConfig"]["maxTokens"] == 1024
