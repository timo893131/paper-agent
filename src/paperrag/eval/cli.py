"""`paperrag eval ...` subcommands."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from ..config import get_settings
from .corpus import DEFAULT_CORPUS, eval_rag, load_corpus, parsed_corpus
from .questions import DEFAULT_QUESTIONS, Locator, load_questions, validate
from .run_info import environment, file_sha256, new_run


def cmd_corpus(args: argparse.Namespace) -> int:
    """Download and index the pinned corpus into the evaluation collections; check SHA256."""
    papers = load_corpus(Path(args.corpus))
    rag = eval_rag()
    results = rag.ingestor().ingest([p.versioned_id for p in papers], force=args.force)
    bad = 0
    recorded: dict[str, str] = {}
    for p, r in zip(papers, results, strict=True):
        rec = rag.catalog.get(p.arxiv_id)
        sha = rec.pdf_sha256 if rec else None
        status = r.status
        if r.status == "error":
            bad += 1
        elif p.sha256 and sha != p.sha256:
            status, bad = "SHA MISMATCH", bad + 1
        elif not p.sha256 and sha:
            recorded[p.versioned_id] = sha
        print(f"{status:12} {p.versioned_id:14} {r.seconds:6.1f}s {r.chunks} {r.error or ''}")
    if recorded and args.record_sha:
        text = Path(args.corpus).read_text()
        for vid, sha in recorded.items():
            text = re.sub(
                rf'(\{{id: {re.escape(vid)}, title: "[^"]*")\}}', rf'\1, sha256: "{sha}"}}', text
            )
        Path(args.corpus).write_text(text)
        print(f"recorded {len(recorded)} checksums in {args.corpus}", file=sys.stderr)
    elif recorded:
        print(f"{len(recorded)} papers have no checksum yet (--record-sha)", file=sys.stderr)
    return 1 if bad else 0


def _locators(rag, corpus) -> dict[str, Locator]:
    return {pid: Locator(doc) for pid, doc in parsed_corpus(rag, corpus).items()}


def cmd_validate(args: argparse.Namespace) -> int:
    """Check the question set. --offline skips the checks that need the corpus PDFs (CI)."""
    corpus = load_corpus(Path(args.corpus))
    questions = load_questions(Path(args.questions))
    locators = None if args.offline else _locators(eval_rag(), corpus)
    problems = validate(questions, {p.arxiv_id for p in corpus}, locators)
    for p in problems:
        print(p)
    counts: dict[str, int] = {}
    for q in questions:
        counts[q.type] = counts.get(q.type, 0) + 1
    papers = {e.arxiv_id for q in questions for e in q.evidence}
    mode = "offline checks" if args.offline else "all checks"
    print(
        f"{len(questions)} questions {counts}, evidence from {len(papers)}/{len(corpus)} papers: "
        f"{'OK' if not problems else f'{len(problems)} problem(s)'} ({mode})",
        file=sys.stderr,
    )
    return 1 if problems else 0


def cmd_retrieval(args: argparse.Namespace) -> int:
    """Recall@k / MRR / nDCG for every chunking strategy x retriever, plus refusal calibration."""
    from . import retrieval

    corpus = load_corpus(Path(args.corpus))
    questions = load_questions(Path(args.questions))
    rag = eval_rag(embedding_model=args.embedding_model)
    locators = _locators(rag, corpus)
    problems = validate(questions, {p.arxiv_id for p in corpus}, locators)
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1
    settings = get_settings()
    strategies = args.strategies or settings.strategies
    run_id, out = new_run("retrieval")
    info = environment() | {
        "run_id": run_id,
        "kind": "retrieval",
        "questions_file": args.questions,
        "questions_sha256": file_sha256(Path(args.questions)),
        "corpus_sha256": file_sha256(Path(args.corpus)),
        "n_questions": len(questions),
        "embedding_model": args.embedding_model or settings.embedding_model,
        "reranker_model": settings.reranker_model,
        "rerank_candidates": rag.candidates,
        "strategies": strategies,
        "variants": [v.name for v in retrieval.VARIANTS],
        "device": settings.device,
    }
    rag.retriever(strategies[0]).retrieve("warm up", k=1, mode="hybrid", rerank=True)
    metrics = retrieval.run(rag, questions, locators, strategies, out, info)
    r = metrics["refusal"]
    print(
        f"refusal threshold {r['threshold']}: test correct refusal "
        f"{r['test']['correct_refusal_rate']}, false refusal {r['test']['false_refusal_rate']}"
    )
    print(f"results: {out}")
    return 0


def _latest(kind: str) -> Path | None:
    runs = sorted(p for p in Path("results", kind).glob("*") if (p / "metrics.json").exists())
    return runs[-1] if runs else None


def cmd_answer(args: argparse.Namespace) -> int:
    """Generate answers with the configured LLM, grade with rules and an LLM judge."""
    import json

    from ..llm import get_llm
    from . import answers

    settings = get_settings()
    corpus = load_corpus(Path(args.corpus))
    questions = load_questions(Path(args.questions))
    if args.ids:
        questions = [q for q in questions if q.id in set(args.ids)]
    rag = eval_rag()
    locators = _locators(rag, corpus)

    min_score, threshold_source = args.min_score, "--min-score"
    if min_score is None:
        src = Path(args.threshold_from) if args.threshold_from else _latest("retrieval")
        if src is None:
            print("no retrieval run to take the refusal threshold from", file=sys.stderr)
            return 1
        min_score = json.loads((src / "metrics.json").read_text())["refusal"]["threshold"]
        threshold_source = str(src / "metrics.json")

    generator = get_llm(settings)
    judge_llm = None
    if not args.no_judge:
        judge_llm = get_llm(
            settings.model_copy(
                update={"llm_model": args.judge_model, "llm_effort": args.judge_effort}
            )
        )
    if args.resume:
        out, run_id = Path(args.resume), Path(args.resume).name
    else:
        run_id, out = new_run("answer", label="agent" if args.agent else "")
    engine = rag.answer_engine(generator, strategy=args.strategy)
    engine.min_score = min_score
    agent_info = None
    if args.agent:
        from ..agent import AgentAnswerEngine, FileTraceStore, build_agent

        if args.recheck_citations:
            print("--recheck-citations does not apply to agent runs", file=sys.stderr)
            return 1
        rag.min_score = min_score  # shown to the agent as a weak-evidence hint per search

        def make_agent():
            # no ingesting: the evaluation index is the pinned corpus and must not change
            return build_agent(rag, generator, settings, strategy=args.strategy, allow_ingest=False)

        agent_info = make_agent().config.__dict__ | {"traces": "traces/<run_id>.json"}
        engine = AgentAnswerEngine(make_agent, store=FileTraceStore(out / "traces"))
    info = environment() | {
        "run_id": run_id,
        "kind": "answer",
        "questions_file": args.questions,
        "questions_sha256": file_sha256(Path(args.questions)),
        "n_questions": len(questions),
        "strategy": args.strategy,
        "retrieval": "hybrid+rerank",
        "top_k": rag.top_k,
        "agent": agent_info,
        "refusal_min_score": min_score,
        "refusal_threshold_source": threshold_source,
        "generator": {
            "provider": settings.llm_provider,
            "model": settings.resolved_model,
            "base_url": settings.llm_base_url,
            "effort": settings.llm_effort,
        },
        "judge": None
        if judge_llm is None
        else {
            "model": args.judge_model,
            "effort": args.judge_effort,
            "max_tokens": answers.JUDGE_MAX_TOKENS,
        },
        "actions": [
            a
            for a, on in (
                ("recheck_citations", args.recheck_citations),
                ("rejudge", args.rejudge),
                ("judge_only", args.judge_only),
            )
            if on
        ],
        "embedding_model": settings.embedding_model,
        "reranker_model": settings.reranker_model,
    }
    if args.recheck_citations:
        if not args.resume:
            print("--recheck-citations needs --resume", file=sys.stderr)
            return 1
        n = answers.recheck_citations(engine, questions, locators, out)
        print(f"citations changed in {n} answers")
    metrics = answers.run(
        engine,
        judge_llm,
        questions,
        locators,
        out,
        info,
        generate=not args.judge_only,
        rejudge=args.rejudge,
    )
    if not metrics["complete"]:
        print(
            f"INCOMPLETE: {len(metrics['missing_answers'])} unanswered, "
            f"{len(metrics['unjudged'])} unjudged; continue with --resume {out}"
        )
    o = metrics["overall"]
    print(
        f"correct refusal {o['correct_refusal_rate']['value']}  "
        f"false refusal {o['false_refusal_rate']['value']}  "
        f"correct {o['correct']['value']}  faithfulness {o['faithfulness']['value']}  "
        f"citation precision {o['citation_precision']['value']}  "
        f"evidence recall {o['evidence_recall']['value']}"
    )
    print(f"results: {out}")
    return 0


def cmd_sample(args: argparse.Namespace) -> int:
    """Stratified random sample of questions for the human spot check."""
    from .review import write_sample

    questions = load_questions(Path(args.questions))
    versions = {p.arxiv_id: p.version for p in load_corpus(Path(args.corpus))}
    path = write_sample(questions, Path(args.out), args.fraction, args.seed, versions)
    print(f"wrote {path}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    """Print README tables from result directories (default: the latest runs)."""
    from . import report

    for kind, render in (("retrieval", report.retrieval_tables), ("answer", report.answer_tables)):
        run = Path(getattr(args, kind)) if getattr(args, kind) else _latest(kind)
        print(f"### {kind}\n")
        print(render(run) if run else "未測")
        print()
    return 0


def add_parser(sub: argparse._SubParsersAction) -> None:
    ev = sub.add_parser("eval", help="evaluation commands").add_subparsers(
        dest="eval_command", required=True
    )
    c = ev.add_parser("corpus", help="download and index the evaluation corpus")
    c.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    c.add_argument("--force", action="store_true")
    c.add_argument("--record-sha", action="store_true", help="write missing checksums to the file")
    c.set_defaults(func=cmd_corpus)

    v = ev.add_parser("validate", help="check evals/questions.jsonl")
    v.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    v.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    v.add_argument("--offline", action="store_true", help="skip checks that need the PDFs")
    v.set_defaults(func=cmd_validate)

    r = ev.add_parser("retrieval", help="retrieval metrics for every chunking x retriever")
    r.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    r.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    r.add_argument("--strategies", nargs="*", help="default: all indexed strategies")
    r.add_argument("--embedding-model", help="e.g. a fine-tuned model (uses evalft collections)")
    r.set_defaults(func=cmd_retrieval)

    a = ev.add_parser("answer", help="end-to-end answers graded by rules and an LLM judge")
    a.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    a.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    a.add_argument("--strategy", default="section")
    a.add_argument("--min-score", type=float, help="refusal threshold (default: calibrated)")
    a.add_argument("--threshold-from", help="retrieval run dir (default: the latest)")
    a.add_argument("--judge-model", default="qwen/qwen3.8-27b")
    a.add_argument("--no-judge", action="store_true")
    a.add_argument(
        "--agent", action="store_true", help="answer with the multi-step agent (traces kept)"
    )
    a.add_argument("--ids", nargs="*", help="only these question ids")
    a.add_argument("--resume", help="results/answer/<run> to continue")
    a.add_argument("--judge-only", action="store_true", help="with --resume: only judge")
    a.add_argument(
        "--judge-effort",
        default="none",
        help="reasoning effort for the judge (none: fits Groq's free output-token limit)",
    )
    a.add_argument("--rejudge", action="store_true", help="with --resume: judge everything again")
    a.add_argument(
        "--recheck-citations",
        action="store_true",
        help="with --resume: re-apply the citation check to saved answers (no LLM calls)",
    )
    a.set_defaults(func=cmd_answer)

    sm = ev.add_parser("sample", help="stratified sample for the human spot check")
    sm.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    sm.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    sm.add_argument("--out", default="evals/review_sample.csv")
    sm.add_argument("--fraction", type=float, default=0.2)
    sm.add_argument("--seed", type=int, default=13)
    sm.set_defaults(func=cmd_sample)

    rp = ev.add_parser("report", help="markdown tables from result files")
    rp.add_argument("--retrieval", help="results/retrieval/<run> (default: latest)")
    rp.add_argument("--answer", help="results/answer/<run> (default: latest)")
    rp.set_defaults(func=cmd_report)
