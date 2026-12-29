"""OpenAI as a provider, and as an opt-in fallback when Ollama is not running."""

import pytest

import llm


@pytest.fixture(autouse=True)
def clean_settings(monkeypatch):
    for name in ("LLM_PROVIDER", "LLM_FALLBACK", "OPENAI_FAST_MODEL", "OPENAI_LARGE_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-a-real-key")
    llm._ollama_checks.clear()
    llm._openai_llm.cache_clear()


def ollama_is(monkeypatch, running):
    probes = []

    def fake_urlopen(url, timeout):
        probes.append(url)
        if not running:
            raise ConnectionRefusedError
        return memoryview(b"")  # any context manager will do

    monkeypatch.setattr(llm, "urlopen", fake_urlopen)
    return probes


def test_without_the_setting_nothing_goes_to_openai(monkeypatch):
    probes = ollama_is(monkeypatch, running=False)

    assert llm.get_llm_provider() == "ollama"
    assert probes == []


def test_openai_is_used_when_ollama_is_not_running(monkeypatch):
    ollama_is(monkeypatch, running=False)
    monkeypatch.setenv("LLM_FALLBACK", "openai")

    assert llm.get_llm_provider() == "openai"
    assert llm.get_model_id() == "openai:test-model"
    assert type(llm.get_llm()).__name__ == "ChatOpenAI"


def test_ollama_is_used_when_it_is_running(monkeypatch):
    ollama_is(monkeypatch, running=True)
    monkeypatch.setenv("LLM_FALLBACK", "openai")

    assert llm.get_llm_provider() == "ollama"


def test_the_check_is_reused_for_a_while(monkeypatch):
    probes = ollama_is(monkeypatch, running=False)
    monkeypatch.setenv("LLM_FALLBACK", "openai")

    llm.get_llm_provider()
    llm.get_llm_provider()

    assert len(probes) == 1


def test_bedrock_never_falls_back(monkeypatch):
    ollama_is(monkeypatch, running=False)
    monkeypatch.setenv("LLM_PROVIDER", "bedrock")
    monkeypatch.setenv("LLM_FALLBACK", "openai")

    assert llm.get_llm_provider() == "bedrock"


def test_a_missing_model_name_is_reported(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.delenv("OPENAI_MODEL")

    with pytest.raises(RuntimeError, match="OPENAI_MODEL"):
        llm.get_llm()
