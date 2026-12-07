"""Answer a question from retrieved chunks, with validated citations and two refusal layers.

1. Retrieval layer: if the best reranker score is below `min_score`, refuse without calling the
   LLM (cheaper, and the model never sees weak evidence it might over-trust).
2. Generation layer: the model is told to reply exactly INSUFFICIENT_EVIDENCE when the sources
   do not answer the question.

Citations are [S1]..[Sk] labels mapped to chunk ids. After generation every label is checked
against the sources actually shown; unknown labels are removed from the answer and counted.
"""

from __future__ import annotations

import re
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from ..llm import LLMProvider, Message, cost_usd
from ..llm.base import LLMError
from .retriever import RetrievalResult, Retriever
from .store import Hit, Mode

SENTINEL = "INSUFFICIENT_EVIDENCE"
REFUSAL_TEXT = "I could not find enough evidence in the indexed papers to answer this question."

SYSTEM_PROMPT = f"""You answer questions about research papers using only the numbered sources \
given with the question.

Rules:
- Support every factual sentence with citations to the sources it relies on, written as [S1] \
or [S1][S3] at the end of the sentence. Cite only labels that appear in the sources.
- Use only information stated in the sources, not background knowledge. If the sources only \
partly answer the question, answer that part and say what is missing.
- If the sources do not contain the information needed, reply with exactly {SENTINEL} and \
nothing else.
- When sources come from different papers, say which paper each claim comes from.
- Be concise: a short paragraph, or a short list when the question asks for one."""

# Models do not always write [S1]. Variants seen from gpt-oss in the evaluation: 【S1】, ［S1］,
# 【S2†L10-L15】 (a line-range suffix), [\u200bS2] (zero-width space) and (S1). All are
# normalised to [S1] before checking; several labels in one bracket are split on commas.
_LABEL = r"S\d+(?:†[^\]】］)）\s,，;]*)?"
_CITE_RE = re.compile(rf"[\[【［(（]\s*({_LABEL}(?:\s*[,，;]\s*{_LABEL})*)\s*[\]】］)）]")
_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff"))


def _pages(h: Hit) -> str:
    return f"p.{h.page_start}" if h.page_start == h.page_end else f"pp.{h.page_start}-{h.page_end}"


def build_prompt(question: str, hits: list[Hit]) -> str:
    blocks = []
    for i, h in enumerate(hits, 1):
        where = ", ".join(x for x in (f"arXiv:{h.arxiv_id}", _pages(h), h.section) if x)
        blocks.append(f"[S{i}] {h.title} ({where})\n{h.text}")
    return "Sources:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


@dataclass
class CitationCheck:
    answer: str  # with invalid labels removed
    cited: list[int]  # valid source numbers (1-based), in order of first use
    invalid: list[str]  # labels that matched no source


def check_citations(text: str, n_sources: int) -> CitationCheck:
    cited: list[int] = []
    invalid: list[str] = []

    def fix(m: re.Match) -> str:
        keep = []
        for label in re.findall(r"S\d+", m.group(1)):
            n = int(label[1:])
            if 1 <= n <= n_sources:
                keep.append(f"S{n}")
                if n not in cited:
                    cited.append(n)
            else:
                invalid.append(label)
        return "".join(f"[{k}]" for k in keep)

    cleaned = _CITE_RE.sub(fix, text.translate(_ZERO_WIDTH))
    cleaned = re.sub(r"[ \t]+([.,;:])", r"\1", cleaned)
    return CitationCheck(answer=cleaned.strip(), cited=cited, invalid=invalid)


def citation_payload(n: int, h: Hit) -> dict[str, Any]:
    return {
        "label": f"S{n}",
        "chunk_id": h.chunk_id,
        "arxiv_id": h.arxiv_id,
        "title": h.title,
        "page_start": h.page_start,
        "page_end": h.page_end,
        "section": h.section,
        "char_start": h.char_start,
        "char_end": h.char_end,
        "text": h.text,
        "score": round(h.score, 4),
    }


def hit_summary(h: Hit, rank: int) -> dict[str, Any]:
    return {
        "rank": rank,
        "chunk_id": h.chunk_id,
        "arxiv_id": h.arxiv_id,
        "title": h.title,
        "page_start": h.page_start,
        "page_end": h.page_end,
        "section": h.section,
        "score": round(h.score, 4),
        "first_stage_rank": h.first_stage_rank,
        "preview": h.text[:240],
    }


@dataclass
class Answer:
    question: str
    answer: str
    refused: bool
    refusal_reason: str | None
    citations: list[dict[str, Any]]
    invalid_citations: list[str]
    retrieval: RetrievalResult | None
    meta: dict[str, Any] = field(default_factory=dict)


class AnswerEngine:
    def __init__(
        self,
        retriever: Retriever,
        llm: LLMProvider,
        k: int = 8,
        min_score: float | None = None,
        max_tokens: int | None = None,
    ):
        self.retriever = retriever
        self.llm = llm
        self.k = k
        self.min_score = min_score
        self.max_tokens = max_tokens

    def stream(
        self,
        question: str,
        arxiv_ids: list[str] | None = None,
        mode: Mode = "hybrid",
        rerank: bool = True,
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Events: retrieval, token*, citations, done — or retrieval, refusal, done."""
        started = time.perf_counter()
        ret = self.retriever.retrieve(
            question, k=self.k, mode=mode, rerank=rerank, arxiv_ids=arxiv_ids
        )
        yield (
            "retrieval",
            {
                "mode": ret.mode,
                "reranked": ret.reranked,
                "timings_ms": ret.timings_ms,
                "hits": [hit_summary(h, i) for i, h in enumerate(ret.hits, 1)],
            },
        )

        def done(**extra: Any) -> tuple[str, dict[str, Any]]:
            total = round((time.perf_counter() - started) * 1000, 1)
            return "done", {"latency_ms": total, "retrieval_ms": ret.timings_ms, **extra}

        if not ret.hits:
            yield "refusal", {"reason": "no_results", "message": REFUSAL_TEXT}
            yield done(refused=True, refusal_reason="no_results", answer=REFUSAL_TEXT)
            return
        if ret.reranked and self.min_score is not None and ret.top_score < self.min_score:
            reason = "low_retrieval_score"
            yield (
                "refusal",
                {
                    "reason": reason,
                    "message": REFUSAL_TEXT,
                    "top_score": ret.top_score,
                    "min_score": self.min_score,
                },
            )
            yield done(refused=True, refusal_reason=reason, answer=REFUSAL_TEXT)
            return

        messages = [
            Message(role="system", content=SYSTEM_PROMPT),
            Message(role="user", content=build_prompt(question, ret.hits)),
        ]
        t_llm = time.perf_counter()
        first_token_ms = None
        buffer, held = [], True  # hold output until it cannot be the refusal sentinel
        final = None
        try:
            for ev in self.llm.stream(messages, max_tokens=self.max_tokens):
                if ev.type == "text":
                    if first_token_ms is None:
                        first_token_ms = round((time.perf_counter() - started) * 1000, 1)
                    if held:
                        buffer.append(ev.text)
                        so_far = "".join(buffer).lstrip()
                        if so_far and not SENTINEL.startswith(so_far[: len(SENTINEL)]):
                            held = False
                            yield "token", {"text": "".join(buffer)}
                    else:
                        yield "token", {"text": ev.text}
                elif ev.type == "done":
                    final = ev.response
        except LLMError as exc:
            yield "error", {"message": str(exc)}
            yield done(
                refused=False,
                error=str(exc),
                llm_ms=round((time.perf_counter() - t_llm) * 1000, 1),
                http=exc.http,
            )
            return

        text = final.text if final else "".join(buffer)
        llm_meta: dict[str, Any] = {
            "llm_ms": round((time.perf_counter() - t_llm) * 1000, 1),
            "first_token_ms": first_token_ms,
        }
        if final is not None:
            llm_meta |= {
                "provider": final.provider,
                "model": final.model,
                "stop_reason": final.stop_reason,
                "usage": {
                    "input_tokens": final.usage.input_tokens,
                    "output_tokens": final.usage.output_tokens,
                    "cache_read_tokens": final.usage.cache_read_tokens,
                },
                "cost_usd": cost_usd(final.provider, final.model, final.usage),
                "http": final.http,
            }
        if text.strip().startswith(SENTINEL):
            yield "refusal", {"reason": "model_insufficient_evidence", "message": REFUSAL_TEXT}
            yield done(
                refused=True,
                refusal_reason="model_insufficient_evidence",
                answer=REFUSAL_TEXT,
                **llm_meta,
            )
            return

        check = check_citations(text, len(ret.hits))
        citations = [citation_payload(n, ret.hits[n - 1]) for n in check.cited]
        yield "citations", {"citations": citations, "invalid": check.invalid}
        yield done(
            refused=False,
            answer=check.answer,
            n_citations=len(citations),
            invalid_citations=check.invalid,
            **llm_meta,
        )

    def answer(self, question: str, **kwargs: Any) -> Answer:
        retrieval_ev: dict[str, Any] = {}
        citations: dict[str, Any] = {"citations": [], "invalid": []}
        final: dict[str, Any] = {}
        for name, data in self.stream(question, **kwargs):
            if name == "retrieval":
                retrieval_ev = data
            elif name == "citations":
                citations = data
            elif name == "done":
                final = data
        return Answer(
            question=question,
            answer=final.get("answer", ""),
            refused=final.get("refused", False),
            refusal_reason=final.get("refusal_reason"),
            citations=citations["citations"],
            invalid_citations=citations["invalid"],
            retrieval=None,
            meta={"retrieval": retrieval_ev, **final},
        )
