"""The agent's tools. Each returns a JSON-serializable result that is shown to the model.

Passages found by `search_papers` get run-wide labels (S1, S2, ...) from a SourceRegistry, so
the final answer cites them the same way the plain RAG answer does, and the same citation
check and grading apply."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..llm import ToolSpec
from ..rag import arxiv
from ..rag.answer import _pages
from ..rag.services import RAG
from ..rag.store import Hit

PASSAGE_CHARS = 1500  # per passage shown to the model; the full chunk is kept for citations


class ToolError(ValueError):
    """Bad arguments or a refused action: reported to the model, which can try again."""


@dataclass
class SourceRegistry:
    hits: list[Hit] = field(default_factory=list)
    _labels: dict[str, int] = field(default_factory=dict)

    def label(self, hit: Hit) -> str:
        if hit.chunk_id not in self._labels:
            self.hits.append(hit)
            self._labels[hit.chunk_id] = len(self.hits)
        return f"S{self._labels[hit.chunk_id]}"


def _str(args: dict[str, Any], key: str, required: bool = True, max_len: int = 500) -> str:
    v = args.get(key)
    if v is None and not required:
        return ""
    if not isinstance(v, str) or not v.strip():
        raise ToolError(f"'{key}' must be a non-empty string")
    return v.strip()[:max_len]


def _int(args: dict[str, Any], key: str, default: int, lo: int, hi: int) -> int:
    v = args.get(key, default)
    if isinstance(v, bool) or not isinstance(v, int | float):
        raise ToolError(f"'{key}' must be an integer")
    return max(lo, min(hi, int(v)))


def _ids(args: dict[str, Any], key: str) -> list[str] | None:
    v = args.get(key)
    if v in (None, []):
        return None
    if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
        raise ToolError(f"'{key}' must be a list of arXiv ids")
    try:
        return [arxiv.parse_id(x)[0] for x in v]
    except arxiv.ArxivError as exc:
        raise ToolError(str(exc)) from exc


class Toolbox:
    def __init__(
        self,
        rag: RAG,
        strategy: str | None = None,
        allow_ingest: bool = True,
        max_ingest: int = 3,
        search_k: int = 6,
        scope: list[str] | None = None,
        arxiv_search: Callable[..., list[arxiv.PaperMeta]] = arxiv.search,
    ):
        self.rag = rag
        self.retriever = rag.retriever(strategy)
        self.allow_ingest = allow_ingest
        self.max_ingest = max_ingest
        self.search_k = search_k
        self.scope = scope  # the run may be restricted to some papers
        self.arxiv_search = arxiv_search
        self.registry = SourceRegistry()
        self.ingested = 0

    def specs(self) -> list[ToolSpec]:
        specs = [
            ToolSpec(
                "list_papers",
                "List the papers in the local index (arXiv id, title, date). "
                "Only these papers can be searched with search_papers.",
                {"type": "object", "properties": {}},
            ),
            ToolSpec(
                "search_papers",
                "Search passages of the indexed papers (hybrid BM25 + dense retrieval, "
                "reranked). Returns passages labelled S1, S2, ... to cite in the answer. "
                "Use focused queries; to compare papers, search each paper separately with "
                "arxiv_ids.",
                {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "what to look for"},
                        "arxiv_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "optional: only search these papers",
                        },
                        "k": {"type": "integer", "description": "passages to return, 1-10"},
                    },
                    "required": ["query"],
                },
            ),
            ToolSpec(
                "search_arxiv",
                "Search arXiv for papers that are not in the local index yet "
                "(titles and abstracts only).",
                {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "max_results": {"type": "integer", "description": "1-5"},
                    },
                    "required": ["query"],
                },
            ),
        ]
        if self.allow_ingest:
            specs.append(
                ToolSpec(
                    "ingest_paper",
                    "Download an arXiv paper and add it to the local index so that "
                    f"search_papers can read it. Slow (seconds to a minute); at most "
                    f"{self.max_ingest} per run.",
                    {
                        "type": "object",
                        "properties": {"arxiv_id": {"type": "string"}},
                        "required": ["arxiv_id"],
                    },
                )
            )
        return specs

    def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        handler = {
            "list_papers": self.list_papers,
            "search_papers": self.search_papers,
            "search_arxiv": self.search_arxiv_,
            "ingest_paper": self.ingest_paper,
        }.get(name)
        if handler is None or (name == "ingest_paper" and not self.allow_ingest):
            raise ToolError(f"unknown tool: {name}")
        if not isinstance(args, dict):
            raise ToolError("arguments must be a JSON object")
        return handler(args)

    # ---- tools ---------------------------------------------------------------------------
    def list_papers(self, args: dict[str, Any]) -> dict[str, Any]:
        papers = [
            {"arxiv_id": r.arxiv_id, "title": r.title, "published": r.published[:10]}
            for r in self.rag.catalog.list()
            if self.scope is None or r.arxiv_id in self.scope
        ]
        return {"papers": papers, "count": len(papers)}

    def search_papers(self, args: dict[str, Any]) -> dict[str, Any]:
        query = _str(args, "query")
        ids = _ids(args, "arxiv_ids")
        if self.scope is not None:
            ids = [i for i in (ids or self.scope) if i in self.scope]
            if not ids:
                raise ToolError(f"this run is limited to the papers {self.scope}")
        if ids:
            # an id that is not indexed would silently match nothing (a model mixing up two
            # arXiv ids then searches in vain); say so, so it can look the id up
            unknown = [i for i in ids if self.rag.catalog.get(i) is None]
            if unknown:
                # name only tools this run offers: a model told about a tool it does not
                # have tries to call it anyway (seen with gpt-oss-20b)
                hint = "Use list_papers to find the right ids"
                hint += ", or ingest_paper if the paper is missing." if self.allow_ingest else "."
                raise ToolError(f"not indexed: {unknown}. {hint}")
        k = _int(args, "k", self.search_k, 1, 10)
        res = self.retriever.retrieve(query, k=k, mode="hybrid", rerank=True, arxiv_ids=ids)
        min_score = self.rag.min_score
        passages = []
        for h in res.hits:
            text = h.text if len(h.text) <= PASSAGE_CHARS else h.text[:PASSAGE_CHARS] + " …"
            passages.append(
                {
                    "label": self.registry.label(h),
                    "arxiv_id": h.arxiv_id,
                    "title": h.title,
                    "where": ", ".join(x for x in (_pages(h), h.section) if x),
                    "score": round(h.score, 3),
                    "text": text,
                }
            )
        out: dict[str, Any] = {"query": query, "passages": passages}
        if res.reranked and min_score is not None and res.top_score is not None:
            # the calibrated retrieval-layer refusal threshold, as a hint to the model
            out["weak_evidence"] = res.top_score < min_score
        return out

    def search_arxiv_(self, args: dict[str, Any]) -> dict[str, Any]:
        query = _str(args, "query", max_len=200)
        n = _int(args, "max_results", 5, 1, 5)
        indexed = {r.arxiv_id for r in self.rag.catalog.list()}
        found = self.arxiv_search(query, max_results=n)
        return {
            "papers": [
                {
                    "arxiv_id": m.versioned_id,
                    "title": m.title,
                    "published": m.published[:10],
                    "abstract": m.abstract[:600],
                    "indexed": m.arxiv_id in indexed,
                }
                for m in found
            ]
        }

    def ingest_paper(self, args: dict[str, Any]) -> dict[str, Any]:
        raw = _str(args, "arxiv_id", max_len=40)
        try:
            base, version = arxiv.parse_id(raw)
        except arxiv.ArxivError as exc:
            raise ToolError(str(exc)) from exc
        if self.ingested >= self.max_ingest:
            raise ToolError(f"ingest limit reached ({self.max_ingest} papers per run)")
        if self.scope is not None and base not in self.scope:
            raise ToolError(f"this run is limited to the papers {self.scope}")
        self.ingested += 1
        [r] = self.rag.ingestor().ingest([f"{base}v{version}" if version else base])
        if r.status == "error":
            raise ToolError(f"ingesting {raw} failed: {r.error}")
        return {
            "arxiv_id": f"{r.arxiv_id}v{r.version}",
            "title": r.title,
            "status": r.status,
            "chunks": r.chunks,
        }
