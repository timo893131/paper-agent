from paperrag.config import DEFAULT_MODELS, Settings
from paperrag.llm import Usage, cost_usd, get_llm
from paperrag.llm.pricing import load_pricing


def test_cost_uses_documented_rates_and_long_context_tier():
    # claude-opus-5-5: $4 in / $0.20 cache read / $20 out per 1M tokens
    assert cost_usd("anthropic", "claude-opus-5-5", Usage(1_000_000, 1_000_000, 1_000_000)) == 24.2
    # gpt-6-luna above 272K input switches to the long-context tier for the whole request
    small = cost_usd("openai", "gpt-6-luna", Usage(input_tokens=1000, output_tokens=0))
    large = cost_usd("openai", "gpt-6-luna", Usage(input_tokens=300_000, output_tokens=0))
    assert small == 0.0001 and large == 0.06


def test_unknown_or_local_models():
    assert cost_usd("openai", "some-new-model", Usage(10, 10)) is None
    assert cost_usd("ollama", "llama3.2", Usage(10, 10)) == 0.0


def test_every_price_names_its_source():
    for entry in load_pricing().values():
        assert entry["source"].startswith("https://") and entry["retrieved"]


def test_provider_selection_from_settings(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    s = Settings(llm_provider="openai")
    llm = get_llm(s)
    assert (llm.name, llm.model) == ("openai", DEFAULT_MODELS["openai"])
    s = Settings(llm_provider="anthropic", llm_model="claude-haiku-5-5", anthropic_api_key="test")
    assert get_llm(s).model == "claude-haiku-5-5"
    assert get_llm(Settings()).name == "fake"


def test_empty_env_values_mean_default(monkeypatch):
    # docker compose passes unset variables as empty strings
    for name in ("LLM_EFFORT", "LLM_MODEL", "ANTHROPIC_API_KEY"):
        monkeypatch.setenv(name, "")
    s = Settings()
    assert s.llm_effort is None and s.llm_model is None and s.anthropic_api_key is None
