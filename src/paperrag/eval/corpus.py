"""The pinned evaluation corpus (evals/corpus.yaml) and its own index."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from ..config import Settings, get_settings
from ..rag.arxiv import parse_id
from ..rag.pdf import ParsedPDF, parse_pdf
from ..rag.services import RAG, build_rag

EVAL_PREFIX = "eval"
EVAL_TABLE = "eval_papers"
DEFAULT_CORPUS = Path("evals/corpus.yaml")


@dataclass
class CorpusPaper:
    arxiv_id: str
    version: int
    title: str
    sha256: str | None = None

    @property
    def versioned_id(self) -> str:
        return f"{self.arxiv_id}v{self.version}"


def load_corpus(path: Path = DEFAULT_CORPUS) -> list[CorpusPaper]:
    data = yaml.safe_load(path.read_text())
    out = []
    for p in data["papers"]:
        base, version = parse_id(p["id"])
        if version is None:
            raise ValueError(f"{p['id']}: corpus ids must pin a version")
        out.append(CorpusPaper(base, version, p["title"], p.get("sha256")))
    return out


def eval_rag(settings: Settings | None = None, embedding_model: str | None = None) -> RAG:
    s = settings or get_settings()
    prefix = EVAL_PREFIX if embedding_model is None else f"{EVAL_PREFIX}ft"
    return build_rag(s, prefix=prefix, catalog_table=EVAL_TABLE, embedding_model=embedding_model)


def pdf_path(rag: RAG, paper: CorpusPaper) -> Path:
    return rag.pdf_dir / f"{paper.versioned_id}.pdf"


def parsed_corpus(rag: RAG, papers: list[CorpusPaper]) -> dict[str, ParsedPDF]:
    """Parse every corpus PDF (already downloaded by `paperrag eval corpus`)."""
    out = {}
    for p in papers:
        path = pdf_path(rag, p)
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: run `paperrag eval corpus` first")
        out[p.arxiv_id] = parse_pdf(path)
    return out
