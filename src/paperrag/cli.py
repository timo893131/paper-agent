"""Command line entry point: `paperrag <command>`."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

from .config import get_settings
from .llm import Message, cost_usd, get_llm


def _llm_check(args: argparse.Namespace) -> int:
    """Send one prompt through the configured provider and print usage and cost."""
    settings = get_settings()
    llm = get_llm(settings)
    print(f"provider={llm.name} model={llm.model}", file=sys.stderr)
    final = None
    for event in llm.stream([Message(role="user", content=args.prompt)]):
        if event.type == "text":
            print(event.text, end="", flush=True)
        else:
            final = event.response
    print()
    if final is not None:
        cost = cost_usd(final.provider, final.model, final.usage)
        print(
            f"served_by={final.model} input_tokens={final.usage.input_tokens} "
            f"output_tokens={final.usage.output_tokens} cost_usd={cost}",
            file=sys.stderr,
        )
    return 0


def _ingest(args: argparse.Namespace) -> int:
    """Download and index arXiv papers (ids may carry a version, e.g. 2005.11401v4)."""
    from .rag.services import get_rag

    ids = list(args.ids)
    if args.file:
        lines = pathlib.Path(args.file).read_text().splitlines()
        ids += [ln.split("#")[0].strip() for ln in lines if ln.split("#")[0].strip()]

    def show(r):
        detail = r.error or " ".join(f"{k}={v}" for k, v in r.chunks.items())
        print(f"{r.status:8} {r.arxiv_id}v{r.version} {r.seconds:6.1f}s {detail}  {r.title[:60]}")

    results = get_rag().ingestor().ingest(ids, force=args.force, on_progress=show)
    return 1 if any(r.status == "error" for r in results) else 0


def _search(args: argparse.Namespace) -> int:
    from .rag.services import get_rag

    res = (
        get_rag()
        .retriever(args.strategy)
        .retrieve(args.query, k=args.k, mode=args.mode, rerank=not args.no_rerank)
    )
    print(f"mode={res.mode} reranked={res.reranked} timings_ms={res.timings_ms}", file=sys.stderr)
    for i, h in enumerate(res.hits, 1):
        print(
            f"{i:2}. {h.score:8.3f}  {h.chunk_id}  p.{h.page_start}-{h.page_end}  {h.section[:40]}"
        )
        print(f"    {h.text[:160]!r}")
    return 0


def _ask(args: argparse.Namespace) -> int:
    from .rag.services import get_rag

    engine = get_rag().answer_engine(get_llm(get_settings()), args.strategy)
    for name, data in engine.stream(args.question, mode=args.mode):
        if name == "token":
            print(data["text"], end="", flush=True)
        elif name == "refusal":
            print(f"[refused: {data['reason']}] {data['message']}")
        elif name == "citations":
            print()
            for c in data["citations"]:
                print(
                    f"  [{c['label']}] {c['title'][:60]} (arXiv:{c['arxiv_id']}, "
                    f"p.{c['page_start']}) {c['section'][:40]}"
                )
            if data["invalid"]:
                print(f"  invalid citations removed: {data['invalid']}")
        elif name == "done":
            keep = {k: v for k, v in data.items() if k != "answer"}
            print(json.dumps(keep, ensure_ascii=False), file=sys.stderr)
    return 0


def _agent(args: argparse.Namespace) -> int:
    """Run the research agent and print each step as it happens."""
    from .agent import build_agent, trace_store
    from .rag import arxiv
    from .rag.services import get_rag

    settings = get_settings()
    scope = [arxiv.parse_id(i)[0] for i in args.ids] if args.ids else None
    agent = build_agent(
        get_rag(),
        get_llm(settings),
        settings,
        scope=scope,
        strategy=args.strategy,
        max_steps=args.max_steps,
        allow_ingest=False if args.no_ingest else None,
    )
    store = trace_store(settings)
    trace = None
    for name, data in agent.run(args.question):
        if name == "step" and data.kind == "llm":
            calls = ", ".join(
                f"{c['name']}({json.dumps(c['arguments'], ensure_ascii=False)})"
                for c in data.output["tool_calls"]
            )
            print(f"#{data.index} model {data.latency_ms:.0f} ms -> {calls or 'final answer'}")
        elif name == "step":
            out = data.output
            if data.error:
                summary = f"ERROR {data.error}"
            elif "passages" in out:
                summary = " ".join(f"{p['label']}:{p['arxiv_id']}" for p in out["passages"])
            else:
                summary = json.dumps(out, ensure_ascii=False)[:160]
            print(f"#{data.index} {data.name} {data.latency_ms:.0f} ms: {summary}")
        elif name == "done":
            trace = data
    assert trace is not None
    store.save(trace)
    print(f"\n[{trace.status}] {trace.answer}")
    for c in trace.citations:
        print(f"  [{c['label']}] {c['title'][:60]} (arXiv:{c['arxiv_id']}, p.{c['page_start']})")
    if trace.invalid_citations:
        print(f"  invalid citations removed: {trace.invalid_citations}")
    totals = trace.totals()
    print(
        json.dumps({"run_id": trace.run_id, "latency_ms": trace.latency_ms} | totals),
        file=sys.stderr,
    )
    print(f"trace: {store.root / (trace.run_id + '.json')}", file=sys.stderr)
    return 0 if trace.status != "error" else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="paperrag")
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("llm-check", help="send one prompt through the configured LLM provider")
    check.add_argument("prompt")
    check.set_defaults(func=_llm_check)

    ing = sub.add_parser("ingest", help="download and index arXiv papers")
    ing.add_argument("ids", nargs="*", help="arXiv ids, e.g. 2005.11401v4")
    ing.add_argument("--file", help="text file with one arXiv id per line (# comments allowed)")
    ing.add_argument("--force", action="store_true", help="re-index papers already indexed")
    ing.set_defaults(func=_ingest)

    for name, fn, helptext in (
        ("search", _search, "retrieval only: show ranked chunks"),
        ("ask", _ask, "answer a question with citations"),
    ):
        sp = sub.add_parser(name, help=helptext)
        sp.add_argument("question" if name == "ask" else "query")
        sp.add_argument("--mode", choices=["bm25", "dense", "hybrid"], default="hybrid")
        sp.add_argument("--strategy", default=None, help="chunking strategy (default: settings)")
        if name == "search":
            sp.add_argument("-k", type=int, default=8)
            sp.add_argument("--no-rerank", action="store_true")
        sp.set_defaults(func=fn)

    ag = sub.add_parser("agent", help="multi-step research agent with an inspectable trace")
    ag.add_argument("question")
    ag.add_argument("--ids", nargs="*", help="limit the run to these indexed papers")
    ag.add_argument("--strategy", default=None, help="chunking strategy (default: settings)")
    ag.add_argument("--max-steps", type=int, default=None)
    ag.add_argument("--no-ingest", action="store_true", help="do not download new papers")
    ag.set_defaults(func=_agent)

    from .eval.cli import add_parser as add_eval_parser

    add_eval_parser(sub)
    from .finetune.cli import add_parser as add_ft_parser

    add_ft_parser(sub)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
