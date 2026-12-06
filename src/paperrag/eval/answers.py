"""End-to-end answer evaluation: run the AnswerEngine on every question, then grade.

Rule-based grades (no LLM, exact):
- refusal: correct refusal rate on unanswerable questions, false refusal rate on answerable ones
- citation precision: share of cited chunks that overlap a gold evidence span (a lower bound:
  a non-gold chunk can also support a claim, the judge below catches that)
- evidence recall: share of gold evidence quotes covered by at least one cited chunk
- invalid citations: labels the model invented, removed by check_citations

LLM-judge grades (a different model family from the generator, to avoid the self-preference
bias reported in the MT-Bench paper):
- correctness against the reference answer: correct / partial / incorrect
- faithfulness: the answer is split into atomic claims; a claim counts as supported only if the
  sources it cites state it. Uncited claims are unsupported.

Generation and judging run in two threads so the two models' rate limits overlap.
"""

from __future__ import annotations

import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ..llm import LLMProvider, Message, cost_usd
from ..llm.base import LLMError
from ..rag.answer import AnswerEngine, check_citations, citation_payload
from .metrics import bootstrap_ci, mean, percentile
from .questions import GoldSpan, Locator, Question, gold_spans, overlaps

JUDGE_MAX_TOKENS = 900  # Groq's free tier caps the judge model at 1000 output tokens per minute
JUDGE_FIELDS = (
    "judge",
    "correctness",
    "faithfulness",
    "judge_usage",
    "judge_model",
    "judge_cost_usd",
    "judge_error",
)

JUDGE_SYSTEM = """You grade answers produced by a question-answering system over research \
papers. You are strict and literal. Reply with one JSON object and nothing else."""

JUDGE_TEMPLATE = """Question:
{question}

Reference answer (written by the dataset author from the papers):
{reference}

System answer (citations like [S1] refer to the sources below):
{answer}

Sources cited by the system:
{sources}

Tasks:
1. correctness: compare the system answer with the reference answer. "correct" if it states \
the key facts of the reference without contradicting it; "partial" if it gets some key facts \
but misses or garbles others; "incorrect" otherwise. Extra correct detail is fine.
2. claims: split the system answer into atomic factual claims (at most 8). For each claim give \
the labels it cites and whether those cited sources state the claim ("supported": true only if \
the cited text says it; a claim with no citation is never supported).

JSON format:
{{"correctness": "correct|partial|incorrect", "reason": "<one sentence>", \
"claims": [{{"claim": "...", "cites": ["S1"], "supported": true}}]}}"""


def _sources_text(citations: list[dict[str, Any]]) -> str:
    if not citations:
        return "(none)"
    return "\n\n".join(
        f"[{c['label']}] arXiv:{c['arxiv_id']} p.{c['page_start']}\n{c['text']}" for c in citations
    )


def parse_judge(text: str) -> dict[str, Any]:
    """Extract the JSON object from the judge reply (tolerates code fences and prose)."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"no JSON object in judge reply: {text[:200]!r}")
    data = json.loads(m.group(0))
    if data.get("correctness") not in ("correct", "partial", "incorrect"):
        raise ValueError(f"bad correctness value: {data.get('correctness')!r}")
    claims = data.get("claims") or []
    if not isinstance(claims, list):
        raise ValueError("claims is not a list")
    data["claims"] = [c for c in claims if isinstance(c, dict) and "supported" in c]
    return data


def judge(llm: LLMProvider, q: Question, answer: str, citations: list[dict[str, Any]]):
    prompt = JUDGE_TEMPLATE.format(
        question=q.question,
        reference=q.answer,
        answer=answer,
        sources=_sources_text(citations),
    )
    messages = [Message("system", JUDGE_SYSTEM), Message("user", prompt)]
    last_error = None
    for _ in range(2):  # one retry on unparsable output
        resp = llm.complete(messages, max_tokens=JUDGE_MAX_TOKENS)
        try:
            return parse_judge(resp.text), resp
        except (ValueError, json.JSONDecodeError) as exc:
            last_error = exc
    raise ValueError(str(last_error))


def rule_grades(citations: list[dict[str, Any]], gold: list[GoldSpan]) -> dict[str, Any]:
    on_gold = [
        any(overlaps(g, c["arxiv_id"], c["char_start"], c["char_end"]) for g in gold)
        for c in citations
    ]
    covered = [
        any(overlaps(g, c["arxiv_id"], c["char_start"], c["char_end"]) for c in citations)
        for g in gold
    ]
    return {
        "citation_precision": mean([1.0 if x else 0.0 for x in on_gold]) if citations else 0.0,
        "evidence_recall": mean([1.0 if x else 0.0 for x in covered]) if gold else 0.0,
    }


def grade_row(row: dict[str, Any], verdict: dict[str, Any] | None) -> dict[str, Any]:
    if verdict is None:
        return row
    claims = verdict["claims"]
    row["judge"] = verdict
    row["correctness"] = verdict["correctness"]
    row["faithfulness"] = (
        mean([1.0 if c.get("supported") is True else 0.0 for c in claims]) if claims else None
    )
    return row


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ans = [r for r in rows if r["type"] != "unanswerable"]
    una = [r for r in rows if r["type"] == "unanswerable"]
    answered = [r for r in ans if not r["refused"] and not r.get("error")]
    judged = [r for r in answered if "correctness" in r]

    def rate(xs: list[bool]) -> dict[str, Any]:
        vals = [1.0 if x else 0.0 for x in xs]
        lo, hi = bootstrap_ci(vals) if vals else (0.0, 0.0)
        return {"value": round(mean(vals), 4), "ci95": [round(lo, 4), round(hi, 4)], "n": len(vals)}

    def avg(xs: list[float]) -> dict[str, Any]:
        lo, hi = bootstrap_ci(xs) if xs else (0.0, 0.0)
        return {"value": round(mean(xs), 4), "ci95": [round(lo, 4), round(hi, 4)], "n": len(xs)}

    out: dict[str, Any] = {
        "n_questions": len(rows),
        "n_answerable": len(ans),
        "n_unanswerable": len(una),
        "errors": sum(1 for r in rows if r.get("error")),
        "correct_refusal_rate": rate([r["refused"] for r in una]),
        "false_refusal_rate": rate([r["refused"] for r in ans]),
        "refusal_reasons": {
            k: sum(1 for r in rows if r.get("refusal_reason") == k)
            for k in sorted({r["refusal_reason"] for r in rows if r.get("refusal_reason")})
        },
        # over answerable questions that were answered
        "citation_precision": avg([r["citation_precision"] for r in answered]),
        "evidence_recall": avg([r["evidence_recall"] for r in answered]),
        "answers_with_invalid_citations": rate([bool(r["invalid_citations"]) for r in answered]),
        "judged": len(judged),
        "correct": rate([r["correctness"] == "correct" for r in judged]),
        "correct_or_partial": rate([r["correctness"] != "incorrect" for r in judged]),
        "faithfulness": avg([r["faithfulness"] for r in judged if r["faithfulness"] is not None]),
        # end-to-end accuracy over all answerable questions: refusing counts as wrong
        "answerable_correct_overall": rate(
            [r.get("correctness") == "correct" for r in ans if not r.get("error")]
        ),
    }
    # Latency by path: answers that went through the LLM, and refusals at the retrieval layer
    # (no LLM call). Mixing them would put the p50 between two different populations.
    llm_rows = [r for r in rows if not r["refused"] and not r.get("error")]
    gate = [r for r in rows if r.get("refusal_reason") == "low_retrieval_score"]
    groups = {
        "answered_latency_ms": [r["latency_ms"] for r in llm_rows],
        "answered_first_token_ms": [r["first_token_ms"] for r in llm_rows if r["first_token_ms"]],
        "answered_llm_ms": [r["llm_ms"] for r in llm_rows if r.get("llm_ms")],
        "retrieval_ms": [sum((r.get("retrieval_ms") or {}).values()) for r in rows],
        "retrieval_refusal_latency_ms": [r["latency_ms"] for r in gate],
    }
    for name, xs in groups.items():
        if xs:
            out[f"{name}_p50"] = round(percentile(xs, 0.5), 1)
            out[f"{name}_p95"] = round(percentile(xs, 0.95), 1)
            out[f"{name}_n"] = len(xs)
    for who in ("generator", "judge"):
        u = [r[f"{who}_usage"] for r in rows if r.get(f"{who}_usage")]
        out[f"{who}_tokens"] = {
            "calls": len(u),
            "input": sum(x["input_tokens"] for x in u),
            "output": sum(x["output_tokens"] for x in u),
        }
        costs = [r.get(f"{who}_cost_usd") for r in rows if r.get(f"{who}_usage")]
        out[f"{who}_cost_usd"] = (
            round(sum(costs), 6) if costs and all(c is not None for c in costs) else None
        )
    return out


def recheck_citations(
    engine: AnswerEngine,
    questions: list[Question],
    locators: dict[str, Locator],
    out_dir: Path,
    progress=print,
) -> int:
    """Re-apply the (fixed) citation check to saved answers without calling the LLM.

    Retrieval is deterministic, so the sources the model saw are recovered by retrieving again;
    the citations already resolved must map to the same chunks, otherwise this refuses.
    Rows whose citations change lose their judgement, so they are judged again.
    """
    path = out_dir / "per_question.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    by_id = {q.id: q for q in questions}
    changed = 0
    for r in rows:
        if r["refused"] or r.get("error"):
            continue
        q = by_id[r["id"]]
        hits = engine.retriever.retrieve(q.question, k=engine.k, mode="hybrid", rerank=True).hits
        for c in r["citations"]:
            n = int(c["label"][1:])
            if n > len(hits) or hits[n - 1].chunk_id != c["chunk_id"]:
                raise RuntimeError(f"{r['id']}: retrieval differs from the original run")
        check = check_citations(r["answer"], len(hits))
        citations = [citation_payload(n, hits[n - 1]) for n in check.cited]
        if [c["chunk_id"] for c in citations] == [c["chunk_id"] for c in r["citations"]]:
            continue
        progress(f"{r['id']}: citations {len(r['citations'])} -> {len(citations)}")
        r.update(answer=check.answer, citations=citations)
        r["invalid_citations"] = r["invalid_citations"] + check.invalid
        r["citations_rechecked"] = True
        if q.answerable:
            r |= rule_grades(citations, gold_spans(q, locators))
        for k in JUDGE_FIELDS:
            r.pop(k, None)
        changed += 1
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return changed


def _needs_judge(row: dict[str, Any], judge_llm: LLMProvider | None) -> bool:
    return (
        judge_llm is not None
        and row["type"] != "unanswerable"
        and not row["refused"]
        and not row.get("error")
        and "correctness" not in row
    )


def run(
    engine: AnswerEngine,
    judge_llm: LLMProvider | None,
    questions: list[Question],
    locators: dict[str, Locator],
    out_dir: Path,
    info: dict[str, Any],
    progress=print,
    generate: bool = True,
    rejudge: bool = False,
) -> dict[str, Any]:
    """Rows go to per_question.jsonl as they finish. A rerun on the same directory keeps every
    generated answer and only generates what is missing and judges what is unjudged, so an
    exhausted daily quota costs no work. Generation stops at the first LLM error (the SDK has
    already retried by then: the quota is gone or the service is down)."""
    answers_path = out_dir / "per_question.jsonl"
    rows: dict[str, dict[str, Any]] = {}
    if answers_path.exists():
        for line in answers_path.read_text().splitlines():
            r = json.loads(line)
            if not r.get("error"):
                if rejudge:
                    for k in JUDGE_FIELDS:
                        r.pop(k, None)
                rows[r["id"]] = r
    config_path = out_dir / "config.json"
    if config_path.exists():  # resuming: keep the original config, record the resume
        first = json.loads(config_path.read_text())
        first.setdefault("resumes", []).append(
            {
                k: info[k]
                for k in ("git_commit", "git_dirty", "timestamp_utc", "judge", "actions")
                if k in info
            }
        )
        info = first
    config_path.write_text(json.dumps(info, indent=2))
    lock = threading.Lock()

    def save() -> None:
        with lock:
            ordered = [rows[q.id] for q in questions if q.id in rows]
            answers_path.write_text("".join(json.dumps(r) + "\n" for r in ordered))

    def judge_job(q: Question, row: dict[str, Any]) -> None:
        row.pop("judge_error", None)
        try:
            verdict, resp = judge(judge_llm, q, row["answer"], row["citations"])
            row["judge_usage"] = {
                "input_tokens": resp.usage.input_tokens + resp.usage.cache_read_tokens,
                "output_tokens": resp.usage.output_tokens,
            }
            row["judge_model"] = resp.model
            row["judge_cost_usd"] = cost_usd(resp.provider, resp.model, resp.usage)
            grade_row(row, verdict)
        except (LLMError, ValueError) as exc:
            row["judge_error"] = str(exc)[:300]
        save()
        verdict_text = row.get("correctness", "judge error")
        progress(f"  judged {q.id}: {verdict_text}, faithfulness {row.get('faithfulness')}")

    by_id = {q.id: q for q in questions}
    pool = ThreadPoolExecutor(max_workers=1)
    for r in list(rows.values()):
        if r["id"] in by_id and _needs_judge(r, judge_llm):
            pool.submit(judge_job, by_id[r["id"]], r)

    for q in questions if generate else []:
        if q.id in rows:
            continue
        a = engine.answer(q.question)
        meta = a.meta
        if meta.get("error"):
            progress(f"{q.id}: generation failed, stopping (rerun with --resume): {meta['error']}")
            break
        row: dict[str, Any] = {
            "id": q.id,
            "type": q.type,
            "question": q.question,
            "reference": q.answer,
            "answer": a.answer,
            "refused": a.refused,
            "refusal_reason": a.refusal_reason,
            "citations": a.citations,
            "invalid_citations": a.invalid_citations,
            "top_score": (meta.get("retrieval", {}).get("hits") or [{}])[0].get("score"),
            "latency_ms": meta.get("latency_ms"),
            "first_token_ms": meta.get("first_token_ms"),
            "llm_ms": meta.get("llm_ms"),
            "retrieval_ms": meta.get("retrieval_ms"),
            "generator_model": meta.get("model"),
            "generator_usage": meta.get("usage"),
            "generator_cost_usd": meta.get("cost_usd"),
        }
        if q.answerable:
            row |= rule_grades(a.citations, gold_spans(q, locators))
        status = "REFUSED " + str(a.refusal_reason) if a.refused else "answered"
        progress(f"{q.id} [{q.type}] {status} ({row['latency_ms']} ms)")
        with lock:
            rows[q.id] = row
        save()
        if _needs_judge(row, judge_llm):
            pool.submit(judge_job, q, row)
    pool.shutdown(wait=True)
    save()

    ordered = [rows[q.id] for q in questions if q.id in rows]
    missing = [q.id for q in questions if q.id not in rows]
    unjudged = [r["id"] for r in ordered if _needs_judge(r, judge_llm)]
    metrics = {
        # README numbers come only from complete runs; partial ones say what is missing
        "complete": not missing and not unjudged,
        "missing_answers": missing,
        "unjudged": unjudged,
        "overall": summarize(ordered),
        "by_type": {
            t: summarize([r for r in ordered if r["type"] == t])
            for t in ("single", "comparison", "unanswerable")
        },
        "judge_errors": len(unjudged),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics
