"""Training data: synthetic queries for passages of the train/val papers, plus hard negatives.

1. Passages: the same parser and `section` chunker the index uses, with the same
   "title — section" prefix, so the model is trained on exactly what it will embed.
2. Queries: an LLM writes one question per sampled passage. By default a small open model
   runs locally on the Colab GPU (no API key); any LLMProvider can be used instead.
3. Filters: drop questions that copy the passage, that refer to "this paper" (meaningless
   without the passage), that are too short or long, duplicates, and any question close to
   a test question (leakage).
4. Hard negatives: for each query, the most similar passage from *another* paper according
   to the base model, skipping candidates scoring above 95% of the positive (likely false
   negatives: another paper stating the same fact).
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

from ..llm import LLMProvider, Message
from ..llm.base import LLMError
from ..rag import arxiv
from ..rag.chunking import STRATEGIES, Tokenizer, chunk_document
from ..rag.embeddings import BGE_QUERY_INSTRUCTION
from ..rag.pdf import parse_pdf
from ..rag.retriever import index_text
from .split import SplitPaper

STRATEGY = "section"
MIN_WORDS = 40  # shorter chunks are headings, captions or fragments
MIN_ALPHA = 0.6  # share of letters among non-space characters; tables fall below this
QUERY_WORDS = (5, 40)
COPY_RUN = 8  # a run of this many words copied from the passage = not a real question
LEAK_JACCARD = 0.5  # word overlap with a test question at or above this = dropped
NEGATIVE_MARGIN = 0.95  # NV-Retriever's "TopK-PercPos" false-negative filter

SYSTEM = "You write search questions for a search engine over research papers."
PROMPT = """Paper: {title}
Section: {section}

Passage:
{text}

Write one question that a researcher could type into a search engine and that this passage \
answers. Rules:
- It must make sense on its own: name the method, model or topic instead of writing \
"this paper", "the passage" or "the authors".
- Do not copy a sentence from the passage.
- At most 30 words.
Reply with the question only."""


@dataclass
class Passage:
    id: str  # chunk id
    arxiv_id: str
    title: str
    section: str
    text: str

    @property
    def document(self) -> str:
        """The text that gets embedded, identical to what the index stores."""
        return index_text(self.title, self.section, self.text)


@dataclass
class Pair:
    query: str
    passage_id: str
    arxiv_id: str
    negative_id: str | None = None


# ---- passages ----------------------------------------------------------------------------
def paper_passages(paper: SplitPaper, pdf_dir: Path, tokenizer: Tokenizer) -> list[Passage]:
    path = arxiv.download_pdf(paper.versioned_id, pdf_dir)
    doc = parse_pdf(path)
    chunks = chunk_document(doc, paper.arxiv_id, STRATEGIES[STRATEGY], tokenizer)
    return [Passage(c.chunk_id, paper.arxiv_id, paper.title, c.section, c.text) for c in chunks]


_SKIP_SECTION = re.compile(r"acknowledg|funding|author contributions|ethics statement", re.I)


def usable(p: Passage) -> bool:
    if len(p.text.split()) < MIN_WORDS or _SKIP_SECTION.search(p.section or ""):
        return False
    chars = [c for c in p.text if not c.isspace()]
    return bool(chars) and sum(c.isalpha() for c in chars) / len(chars) >= MIN_ALPHA


def sample(passages: list[Passage], n: int, seed: int) -> list[Passage]:
    """Up to n usable passages per paper, the same ones on every run."""
    by_paper: dict[str, list[Passage]] = {}
    for p in passages:
        if usable(p):
            by_paper.setdefault(p.arxiv_id, []).append(p)
    out = []
    for pid in sorted(by_paper):
        group = by_paper[pid]
        rng = random.Random(f"{seed}-{pid}")
        out += rng.sample(group, min(n, len(group)))
    return out


# ---- query generation ----------------------------------------------------------------------
class QueryGenerator(Protocol):
    name: str

    def generate(self, passages: list[Passage]) -> list[str]: ...


def _messages(p: Passage) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM},
        {
            "role": "user",
            "content": PROMPT.format(title=p.title, section=p.section or "-", text=p.text),
        },
    ]


class TransformersGenerator:
    """A local instruction model (default Qwen2.5-1.5B-Instruct) with greedy decoding, so the
    same passages give the same questions. Needs a GPU to be fast; works on CPU for tests."""

    def __init__(
        self,
        model: str = "Qwen/Qwen2.5-1.5B-Instruct",
        batch_size: int = 16,
        max_new_tokens: int = 64,
        device: str | None = None,
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = model
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model, padding_side="left")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model, dtype=dtype).to(self.device)
        self.model.eval()
        self.batch_size = batch_size
        self.max_new_tokens = max_new_tokens

    def generate(self, passages: list[Passage]) -> list[str]:
        import torch

        out: list[str] = []
        for i in range(0, len(passages), self.batch_size):
            batch = passages[i : i + self.batch_size]
            texts = [
                self.tok.apply_chat_template(
                    _messages(p), tokenize=False, add_generation_prompt=True
                )
                for p in batch
            ]
            enc = self.tok(texts, return_tensors="pt", padding=True).to(self.device)
            with torch.no_grad():
                gen = self.model.generate(
                    **enc,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id,
                )
            new = gen[:, enc["input_ids"].shape[1] :]
            out += self.tok.batch_decode(new, skip_special_tokens=True)
        return out


class ProviderGenerator:
    """Any configured LLM provider (e.g. Groq). Mind free-tier daily token limits."""

    def __init__(self, llm: LLMProvider, max_tokens: int = 200):
        self.llm = llm
        self.name = getattr(llm, "model", "llm")
        self.max_tokens = max_tokens

    def generate(self, passages: list[Passage]) -> list[str]:
        out = []
        for p in passages:
            m = _messages(p)
            try:
                resp = self.llm.complete(
                    [Message("system", m[0]["content"]), Message("user", m[1]["content"])],
                    max_tokens=self.max_tokens,
                )
                out.append(resp.text)
            except LLMError:
                out.append("")
        return out


# ---- filters ----------------------------------------------------------------------------------
_GENERIC = re.compile(
    r"\b(this|the|that) (passage|paper|text|section|study|work|article|excerpt)\b"
    r"|\bthe authors?\b|\bmentioned above\b",
    re.I,
)


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def clean_query(raw: str) -> str:
    """First non-empty line, without list markers, quotes or a 'Question:' label."""
    line = next((x.strip() for x in raw.strip().splitlines() if x.strip()), "")
    line = re.sub(r"^(question\s*[:：]|q\s*[:：]|[-*•]|\d+[.)])\s*", "", line, flags=re.I)
    return line.strip().strip("\"'“”").strip()


def copies_passage(query: str, passage: str, run: int = COPY_RUN) -> bool:
    q, p = words(query), " ".join(words(passage))
    return any(" ".join(q[i : i + run]) in p for i in range(len(q) - run + 1))


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def reject_reason(query: str, passage: Passage, test_sets: list[set[str]]) -> str | None:
    n = len(query.split())
    if not query:
        return "empty"
    if not QUERY_WORDS[0] <= n <= QUERY_WORDS[1]:
        return "length"
    if _GENERIC.search(query):
        return "refers_to_passage"
    if re.search(r"\[\d", query):
        return "cites_reference"  # "[7]" means nothing outside the paper
    if copies_passage(query, passage.text):
        return "copies_passage"
    qs = set(words(query))
    if any(jaccard(qs, t) >= LEAK_JACCARD for t in test_sets):
        return "near_test_question"
    return None


def make_pairs(
    passages: list[Passage], raw_queries: list[str], test_questions: list[str]
) -> tuple[list[Pair], Counter]:
    test_sets = [set(words(t)) for t in test_questions]
    pairs, reasons, seen = [], Counter(), set()
    for p, raw in zip(passages, raw_queries, strict=True):
        q = clean_query(raw)
        if q and not q.endswith("?"):
            q += "?"
        reason = reject_reason(q, p, test_sets)
        key = " ".join(words(q))
        if reason is None and key in seen:
            reason = "duplicate"
        if reason:
            reasons[reason] += 1
            continue
        seen.add(key)
        pairs.append(Pair(q, p.id, p.arxiv_id))
    reasons["kept"] = len(pairs)
    return pairs, reasons


# ---- hard negatives -----------------------------------------------------------------------------
def mine_negatives(
    pairs: list[Pair],
    passages: list[Passage],
    encode_queries,
    encode_documents,
    margin: float = NEGATIVE_MARGIN,
    top: int | None = None,
) -> Counter:
    """Fill pair.negative_id in place. encode_* return L2-normalised numpy arrays."""
    import numpy as np

    index = {p.id: i for i, p in enumerate(passages)}
    docs = encode_documents([p.document for p in passages])
    qs = encode_queries([BGE_QUERY_INSTRUCTION + pr.query for pr in pairs])
    sims = qs @ docs.T
    stats: Counter = Counter()
    for k, pr in enumerate(pairs):
        pos = sims[k, index[pr.passage_id]]
        for j in np.argsort(-sims[k])[:top]:
            cand = passages[j]
            if cand.arxiv_id == pr.arxiv_id:
                continue  # same paper: too likely to also answer the question
            if sims[k, j] >= margin * pos:
                stats["skipped_as_likely_false_negative"] += 1
                continue
            pr.negative_id = cand.id
            stats["with_negative"] += 1
            break
        else:
            stats["no_negative"] += 1
    return stats


# ---- files ---------------------------------------------------------------------------------
def write_jsonl(rows, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(asdict(r), ensure_ascii=False) + "\n" for r in rows))


def read_passages(path: Path) -> list[Passage]:
    return [Passage(**json.loads(x)) for x in path.read_text().splitlines() if x.strip()]


def read_pairs(path: Path) -> list[Pair]:
    return [Pair(**json.loads(x)) for x in path.read_text().splitlines() if x.strip()]
