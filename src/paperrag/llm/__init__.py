"""LLM provider layer: one interface over OpenAI, Anthropic, Ollama and a fake for tests."""

from ..config import Settings, get_settings
from .base import (
    LLMError,
    LLMProvider,
    LLMRefusal,
    LLMResponse,
    Message,
    StreamEvent,
    ToolCall,
    ToolSpec,
    Usage,
)
from .pricing import cost_usd

__all__ = [
    "LLMError",
    "LLMProvider",
    "LLMRefusal",
    "LLMResponse",
    "Message",
    "StreamEvent",
    "ToolCall",
    "ToolSpec",
    "Usage",
    "cost_usd",
    "get_llm",
]


def _secret(value) -> str | None:
    return value.get_secret_value() if value else None


def get_llm(settings: Settings | None = None) -> LLMProvider:
    """Build the provider selected by LLM_PROVIDER / LLM_MODEL."""
    s = settings or get_settings()
    model = s.resolved_model
    if s.llm_provider == "openai":
        from .openai_provider import OpenAIProvider

        return OpenAIProvider(
            model,
            api_key=_secret(s.openai_api_key),
            effort=s.llm_effort,
            max_tokens=s.llm_max_tokens,
        )
    if s.llm_provider == "anthropic":
        from .anthropic_provider import AnthropicProvider

        return AnthropicProvider(
            model,
            api_key=_secret(s.anthropic_api_key),
            effort=s.llm_effort,
            max_tokens=s.llm_max_tokens,
            fallbacks=s.anthropic_fallbacks,
        )
    if s.llm_provider == "openai_compatible":
        from .openai_compat_provider import OpenAICompatibleProvider

        if not s.llm_base_url:
            raise ValueError("LLM_BASE_URL must be set for LLM_PROVIDER=openai_compatible")
        return OpenAICompatibleProvider(
            model,
            base_url=s.llm_base_url,
            api_key=_secret(s.llm_api_key),
            effort=s.llm_effort,
            max_tokens=s.llm_max_tokens,
            max_retries=s.llm_max_retries,
        )
    if s.llm_provider == "ollama":
        from .ollama_provider import OllamaProvider

        return OllamaProvider(model, host=s.ollama_host, max_tokens=s.llm_max_tokens)
    from .fake import FakeProvider

    return FakeProvider(model)
