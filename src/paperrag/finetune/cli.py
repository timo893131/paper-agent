"""`paperrag ft ...` subcommands (see notebooks/finetune_bge_small.ipynb)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ..eval.corpus import DEFAULT_CORPUS, load_corpus
from .split import DEFAULT_SPLIT, build_split, check_disjoint, dump_split, load_split

DATA_DIR = Path("data/finetune")
RUN_DIR = Path("data/finetune/run")


def cmd_split(args: argparse.Namespace) -> int:
    test_ids = {p.arxiv_id for p in load_corpus(Path(args.corpus))}
    if Path(args.out).exists() and not args.force:
        split = load_split(Path(args.out))
    else:
        split = build_split(test_ids, args.n_train, args.n_val)
        dump_split(split, Path(args.out))
    problems = check_disjoint(split, test_ids)
    for p in problems:
        print(p)
    print(
        f"train {len(split.train)} / val {len(split.val)} papers, test {len(test_ids)} "
        f"(evaluation corpus): {'OK' if not problems else 'NOT DISJOINT'}",
        file=sys.stderr,
    )
    return 1 if problems else 0


def cmd_data(args: argparse.Namespace) -> int:
    """Passages, synthetic queries, filters and hard negatives for the train/val papers."""
    import hashlib
    import json
    import time

    from ..eval.questions import load_questions
    from ..eval.run_info import environment
    from ..rag.chunking import HFTokenizer
    from . import data as D

    split = load_split(Path(args.split))
    test_ids = {p.arxiv_id for p in load_corpus(Path(args.corpus))}
    if problems := check_disjoint(split, test_ids):
        print("\n".join(problems), file=sys.stderr)
        return 1
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = HFTokenizer(args.base_model)
    pdf_dir = Path(args.pdf_dir)

    if args.generator == "local":
        gen = D.TransformersGenerator(args.gen_model, batch_size=args.gen_batch)
    else:
        from ..llm import get_llm

        gen = D.ProviderGenerator(get_llm())
    test_questions = [q.question for q in load_questions(Path(args.questions))]

    stats: dict = {"generator": gen.name, "per_paper": args.per_paper, "sets": {}}
    for name, papers in (("train", split.train), ("val", split.val)):
        papers = papers[: args.limit_papers] if args.limit_papers else papers
        passages, failed = [], []
        for i, p in enumerate(papers, 1):
            try:
                passages += D.paper_passages(p, pdf_dir, tokenizer)
            except Exception as exc:  # a missing or unparsable PDF must not stop the run
                failed.append({"id": p.versioned_id, "error": f"{type(exc).__name__}: {exc}"})
            print(f"[{name}] parsed {i}/{len(papers)} papers", end="\r", file=sys.stderr)
        picked = D.sample(passages, args.per_paper, args.seed)
        t = time.perf_counter()
        raw = gen.generate(picked)
        gen_s = round(time.perf_counter() - t, 1)
        pairs, reasons = D.make_pairs(picked, raw, test_questions)
        D.write_jsonl(passages, out / f"passages_{name}.jsonl")
        D.write_jsonl(pairs, out / f"pairs_{name}.jsonl")
        (out / f"raw_queries_{name}.jsonl").write_text(
            "".join(
                json.dumps({"passage_id": p.id, "raw": r}, ensure_ascii=False) + "\n"
                for p, r in zip(picked, raw, strict=True)
            )
        )
        stats["sets"][name] = {
            "papers": len(papers),
            "papers_failed": failed,
            "passages": len(passages),
            "passages_usable": sum(D.usable(p) for p in passages),
            "sampled": len(picked),
            "generation_seconds": gen_s,
            "filter": dict(reasons),
        }
        print(f"\n[{name}] {len(pairs)} pairs kept of {len(picked)}: {dict(reasons)}")

    # hard negatives for the training pairs, mined with the base model
    from sentence_transformers import SentenceTransformer

    train_passages = D.read_passages(out / "passages_train.jsonl")
    train_pairs = D.read_pairs(out / "pairs_train.jsonl")
    model = SentenceTransformer(args.base_model)

    def enc(texts):
        return model.encode(texts, batch_size=64, normalize_embeddings=True)

    neg = D.mine_negatives(train_pairs, train_passages, enc, enc)
    D.write_jsonl(train_pairs, out / "pairs_train.jsonl")
    stats["hard_negatives"] = dict(neg) | {"margin": D.NEGATIVE_MARGIN, "miner": args.base_model}
    stats["prompt_sha256"] = hashlib.sha256((D.SYSTEM + D.PROMPT).encode()).hexdigest()[:16]
    stats["environment"] = environment()
    (out / "data_stats.json").write_text(json.dumps(stats, indent=2))
    print(f"hard negatives: {dict(neg)}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from . import data as D
    from .train import TrainConfig, train

    d = Path(args.data)
    cfg = TrainConfig(
        base_model=args.base_model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        seed=args.seed,
        use_negatives=not args.no_negatives,
    )
    summary = train(
        cfg,
        D.read_pairs(d / "pairs_train.jsonl"),
        D.read_passages(d / "passages_train.jsonl"),
        D.read_pairs(d / "pairs_val.jsonl"),
        D.read_passages(d / "passages_val.jsonl"),
        Path(args.out),
        max_steps=args.max_steps,
    )
    b, a = summary["val_before"], summary["val_after_best"]
    m = summary["selection_metric"]
    verdict = (
        "improved" if a[m] > b[m] else "NOT improved: the base model is as good or better on val"
    )
    print(f"val {m}: base {b[m]} -> fine-tuned (best epoch) {a[m]}: {verdict}")
    print(f"model: {summary['model_dir']}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    """The stage 3 retrieval evaluation on the test papers, with any embedding model.

    --memory runs on embedded Qdrant and an in-process catalog (no Docker), indexing the
    evaluation corpus from scratch in this process."""
    import os

    from ..config import get_settings
    from ..eval import retrieval
    from ..eval.corpus import eval_rag, parsed_corpus
    from ..eval.questions import Locator, load_questions, validate
    from ..eval.run_info import environment, file_sha256, new_run

    if args.memory:
        os.environ["QDRANT_URL"] = ":memory:"
        os.environ["DATABASE_URL"] = "memory"
    if args.strategies:  # index only what is evaluated
        os.environ["INDEX_STRATEGIES"] = ",".join(args.strategies)
    get_settings.cache_clear()
    settings = get_settings()
    model = None if args.model == "base" else args.model
    corpus = load_corpus(Path(args.corpus))
    questions = load_questions(Path(args.questions))
    rag = eval_rag(embedding_model=model)

    if args.memory or args.index:
        results = rag.ingestor().ingest([p.versioned_id for p in corpus], force=True)
        bad = [r for r in results if r.status == "error"]
        for p in corpus:
            rec = rag.catalog.get(p.arxiv_id)
            if p.sha256 and rec and rec.pdf_sha256 != p.sha256:
                bad.append(p)
        if bad:
            print(f"indexing failed or SHA mismatch: {bad}", file=sys.stderr)
            return 1

    locators = {pid: Locator(doc) for pid, doc in parsed_corpus(rag, corpus).items()}
    if problems := validate(questions, {p.arxiv_id for p in corpus}, locators):
        print("\n".join(problems), file=sys.stderr)
        return 1
    strategies = args.strategies or settings.strategies
    run_id, out = new_run("finetune", label=args.label)
    info = environment() | {
        "run_id": run_id,
        "kind": "retrieval",
        "label": args.label,
        "questions_sha256": file_sha256(Path(args.questions)),
        "corpus_sha256": file_sha256(Path(args.corpus)),
        "n_questions": len(questions),
        "embedding_model": args.model if model else settings.embedding_model,
        "reranker_model": settings.reranker_model,
        "rerank_candidates": rag.candidates,
        "strategies": strategies,
        "variants": [v.name for v in retrieval.VARIANTS],
        "device": settings.device,
        "backend": "qdrant embedded (:memory:)" if args.memory else settings.qdrant_url,
    }
    rag.retriever(strategies[0]).retrieve("warm up", k=1, mode="hybrid", rerank=True)
    retrieval.run(rag, questions, locators, strategies, out, info)
    print(f"results: {out}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    import json

    from .compare import compare

    base, other = Path(args.base), Path(args.other)
    result = compare(base, other)
    out = Path(args.out) if args.out else other / "compare_vs_base.json"
    out.write_text(json.dumps(result, indent=1))
    for name, r in result["configs"].items():
        m = r["mrr@10"]
        lo, hi = m["diff_ci95"]
        print(
            f"{name:24} MRR@10 {m['base']:.3f} -> {m['other']:.3f}  diff {m['diff']:+.3f} "
            f"[{lo:+.3f}, {hi:+.3f}]  better {m['better']} / worse {m['worse']}"
        )
    print(f"wrote {out}")
    return 0


def cmd_bundle(args: argparse.Namespace) -> int:
    """Zip what comes back from Colab: metrics, configs, logs, data statistics and the
    generated queries (ids only, no paper text). Model weights are not included."""
    import json
    import zipfile

    d, run = Path(args.data), Path(args.run)
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(Path("results/finetune").rglob("*")):
            if f.is_file():
                z.write(f, f.as_posix())
        for name in ("data_stats.json", "pairs_train.jsonl", "pairs_val.jsonl"):
            if (d / name).exists():
                z.write(d / name, f"finetune/data/{name}")
        summary = run / "train_summary.json"
        if summary.exists():
            z.write(summary, "finetune/train_summary.json")
        z.writestr("finetune/split.yaml", Path(args.split).read_text())
        z.writestr("finetune/README.txt", "Unzip at the repository root and send it back.\n")
    print(f"wrote {args.out}")
    print(json.dumps({"files": len(zipfile.ZipFile(args.out).namelist())}))
    return 0


def add_parser(sub: argparse._SubParsersAction) -> None:
    ft = sub.add_parser("ft", help="embedding fine-tuning").add_subparsers(
        dest="ft_command", required=True
    )
    s = ft.add_parser("split", help="choose (once) or check the train/val papers")
    s.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    s.add_argument("--out", default=str(DEFAULT_SPLIT))
    s.add_argument("--n-train", type=int, default=120)
    s.add_argument("--n-val", type=int, default=15)
    s.add_argument("--force", action="store_true", help="rebuild even if the file exists")
    s.set_defaults(func=cmd_split)

    base = "BAAI/bge-small-en-v1.5"
    d = ft.add_parser("data", help="passages, synthetic queries and hard negatives")
    d.add_argument("--split", default=str(DEFAULT_SPLIT))
    d.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    d.add_argument("--questions", default="evals/questions.jsonl")
    d.add_argument("--out", default=str(DATA_DIR))
    d.add_argument("--pdf-dir", default="data/pdfs")
    d.add_argument("--base-model", default=base)
    d.add_argument("--generator", choices=["local", "llm"], default="local")
    d.add_argument("--gen-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    d.add_argument("--gen-batch", type=int, default=16)
    d.add_argument("--per-paper", type=int, default=20)
    d.add_argument("--limit-papers", type=int, help="smoke test: first N papers per set")
    d.add_argument("--seed", type=int, default=13)
    d.set_defaults(func=cmd_data)

    t = ft.add_parser("train", help="fine-tune with MultipleNegativesRankingLoss")
    t.add_argument("--data", default=str(DATA_DIR))
    t.add_argument("--out", default=str(RUN_DIR))
    t.add_argument("--base-model", default=base)
    t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--batch-size", type=int, default=64)
    t.add_argument("--lr", type=float, default=2e-5)
    t.add_argument("--seed", type=int, default=13)
    t.add_argument("--no-negatives", action="store_true")
    t.add_argument("--max-steps", type=int, default=-1, help="smoke test")
    t.set_defaults(func=cmd_train)

    e = ft.add_parser("evaluate", help="retrieval eval on the test papers with a given model")
    e.add_argument("--model", default="base", help="'base' or a model directory")
    e.add_argument("--label", required=True, help="e.g. base, finetuned")
    e.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    e.add_argument("--questions", default="evals/questions.jsonl")
    e.add_argument("--strategies", nargs="*")
    e.add_argument("--memory", action="store_true", help="embedded Qdrant, no Docker")
    e.add_argument("--index", action="store_true", help="(re)index the corpus first")
    e.set_defaults(func=cmd_evaluate)

    c = ft.add_parser("compare", help="paired bootstrap of two retrieval runs")
    c.add_argument("base", help="results dir of the base model")
    c.add_argument("other", help="results dir of the fine-tuned model")
    c.add_argument("--out", help="default: <other>/compare_vs_base.json")
    c.set_defaults(func=cmd_compare)

    b = ft.add_parser("bundle", help="zip the results to send back from Colab")
    b.add_argument("--data", default=str(DATA_DIR))
    b.add_argument("--run", default=str(RUN_DIR))
    b.add_argument("--split", default=str(DEFAULT_SPLIT))
    b.add_argument("--out", default="finetune_results.zip")
    b.set_defaults(func=cmd_bundle)
