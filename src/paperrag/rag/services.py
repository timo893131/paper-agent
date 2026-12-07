"""Wire RAG components from settings. Heavy objects (models, clients) are built once."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from qdrant_client import QdrantClient

from ..config import Settings, get_settings
from ..llm import LLMProvider
from .answer import AnswerEngine
from .catalog import Catalog, MemoryCatalog, PostgresCatalog
from .chunking import STRATEGIES, HFTokenizer, Tokenizer
from .embeddings import Embedder, SentenceTransformerEmbedder
from .ingest import Ingestor
from .rerank import CrossEncoderReranker, Reranker
from .retriever import Retriever
from .sparse import BM25Encoder
from .store import ChunkStore, collection_name


@dataclass
class RAG:
    """Everything the API, CLI and evaluation need, built from one set of choices."""

    stores: dict[str, ChunkStore]
    embedder: Embedder
    tokenizer: Tokenizer
    reranker: Reranker | None
    catalog: Catalog
    pdf_dir: Path
    default_strategy: str
    candidates: int = 50
    top_k: int = 8
    min_score: float | None = None

    def retriever(self, strategy: str | None = None) -> Retriever:
        name = strategy or self.default_strategy
        if name not in self.stores:
            raise KeyError(f"unknown or unindexed chunking strategy: {name}")
        return Retriever(
            self.stores[name], self.embedder, BM25Encoder(), self.reranker, self.candidates
        )

    def ingestor(self) -> Ingestor:
        return Ingestor(self.stores, self.embedder, self.tokenizer, self.catalog, self.pdf_dir)

    def answer_engine(self, llm: LLMProvider, strategy: str | None = None) -> AnswerEngine:
        return AnswerEngine(self.retriever(strategy), llm, k=self.top_k, min_score=self.min_score)


def build_stores(client: QdrantClient, prefix: str, strategies: list[str], embedder: Embedder):
    unknown = [s for s in strategies if s not in STRATEGIES]
    if unknown:
        raise ValueError(f"unknown chunking strategies {unknown}; choose from {list(STRATEGIES)}")
    return {
        s: ChunkStore(client, collection_name(prefix, s, embedder.name), embedder.dim)
        for s in strategies
    }


@lru_cache
def _embedder(name: str, device: str) -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(name, device=device)


@lru_cache
def _reranker(name: str, device: str) -> CrossEncoderReranker:
    return CrossEncoderReranker(name, device=device)


@lru_cache
def _tokenizer(name: str) -> HFTokenizer:
    return HFTokenizer(name)


def build_rag(
    s: Settings | None = None,
    prefix: str | None = None,
    catalog_table: str = "papers",
    embedding_model: str | None = None,
) -> RAG:
    """prefix / catalog_table / embedding_model override settings (the evaluation uses its own
    collections and catalog table, and may swap in a fine-tuned embedding model)."""
    s = s or get_settings()
    embedder = _embedder(embedding_model or s.embedding_model, s.device)
    # ":memory:" / "memory": embedded Qdrant and an in-process catalog, for notebooks (Colab)
    # and one-shot evaluation runs that should not need Docker. Nothing persists.
    if s.qdrant_url == ":memory:":
        client = QdrantClient(":memory:")
    else:
        client = QdrantClient(url=s.qdrant_url, timeout=60)
    catalog = (
        MemoryCatalog()
        if s.database_url == "memory"
        else PostgresCatalog(s.database_url, table=catalog_table)
    )
    return RAG(
        stores=build_stores(client, prefix or s.qdrant_prefix, s.strategies, embedder),
        embedder=embedder,
        tokenizer=_tokenizer(embedding_model or s.embedding_model),
        reranker=_reranker(s.reranker_model, s.device) if s.reranker_model else None,
        catalog=catalog,
        pdf_dir=Path(s.data_dir) / "pdfs",
        default_strategy=s.chunk_strategy,
        candidates=s.retrieval_candidates,
        top_k=s.retrieval_top_k,
        min_score=s.refusal_min_score,
    )


@lru_cache
def get_rag() -> RAG:
    return build_rag()
