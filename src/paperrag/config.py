"""Runtime settings, read from environment variables (and an optional .env file)."""

from functools import lru_cache
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

Provider = Literal["openai", "anthropic", "ollama", "openai_compatible", "fake"]

# Defaults checked against each provider's official documentation (see docs/decisions.md).
DEFAULT_MODELS: dict[str, str] = {
    "openai": "gpt-6-luna",
    "anthropic": "claude-opus-5-5",
    "ollama": "llama3.2",
    # No default: depends on the server (e.g. Groq: openai/gpt-oss-120b). Set LLM_MODEL.
    "openai_compatible": "",
    "fake": "fake-echo",
}


class Settings(BaseSettings):
    # env_ignore_empty: docker compose passes unset variables as "", which must mean "default".
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", env_ignore_empty=True)

    llm_provider: Provider = "fake"
    llm_model: str | None = None
    # Reasoning effort for providers that support it (OpenAI, Anthropic); None = provider default.
    llm_effort: str | None = None
    llm_max_tokens: int = 16000

    openai_api_key: SecretStr | None = None
    # Optional: the Anthropic SDK also resolves credentials from `ant auth login` profiles.
    anthropic_api_key: SecretStr | None = None
    # Server-side refusal fallback for the Claude models that support it.
    anthropic_fallbacks: bool = True
    ollama_host: str = "http://localhost:11434"
    # openai_compatible: e.g. https://api.groq.com/openai/v1 ; the key may be injected by a proxy.
    llm_base_url: str | None = None
    llm_api_key: SecretStr | None = None
    llm_max_retries: int = 8  # 429s on free tiers are retried, honouring Retry-After

    database_url: str = "postgresql://paperrag:paperrag@localhost:5432/paperrag"
    qdrant_url: str = "http://localhost:6333"
    # Query log (every API question and agent run): Postgres, or JSON files under data_dir/traces
    trace_backend: Literal["postgres", "file"] = "postgres"

    # ---- RAG ----------------------------------------------------------------------------
    data_dir: str = "data"  # downloaded PDFs are cached under data/pdfs
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    device: str = "cpu"
    qdrant_prefix: str = "paperrag"
    # Strategies built at ingest (comma-separated) and the one used to answer questions.
    index_strategies: str = "section,fixed256,fixed512"
    chunk_strategy: str = "section"
    retrieval_candidates: int = 50  # per first-stage retriever, before reranking
    retrieval_top_k: int = 8  # chunks shown to the LLM
    # Retrieval-layer refusal: minimum reranker score of the best chunk. Unset = disabled
    # until it is calibrated on the evaluation set's unanswerable questions (stage 3).
    refusal_min_score: float | None = None
    warm_up: bool = True  # API: load models in the background at startup

    # ---- agent --------------------------------------------------------------------------
    agent_max_steps: int = 8  # model calls per run, including the final answer
    agent_max_tool_calls: int = 16
    agent_max_total_tokens: int = 60_000
    agent_allow_ingest: bool = True  # the agent may download and index arXiv papers
    agent_max_ingest: int = 3  # papers per run

    @property
    def strategies(self) -> list[str]:
        names = [s.strip() for s in self.index_strategies.split(",") if s.strip()]
        if self.chunk_strategy not in names:
            names.append(self.chunk_strategy)
        return names

    @property
    def resolved_model(self) -> str:
        model = self.llm_model or DEFAULT_MODELS[self.llm_provider]
        if not model:
            raise ValueError(f"LLM_MODEL must be set for LLM_PROVIDER={self.llm_provider}")
        return model


@lru_cache
def get_settings() -> Settings:
    return Settings()
