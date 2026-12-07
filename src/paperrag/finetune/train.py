"""Fine-tune the embedding model with MultipleNegativesRankingLoss.

Each batch: (query, positive passage, hard negative). The other passages in the batch act as
extra negatives, which is why the batch sampler avoids duplicate texts in a batch. The
checkpoint with the best validation MRR@10 is kept; the validation papers never appear in
training, and the test papers (the evaluation corpus) are not used at all here.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..rag.embeddings import BGE_QUERY_INSTRUCTION
from .data import Pair, Passage


@dataclass
class TrainConfig:
    base_model: str = "BAAI/bge-small-en-v1.5"
    epochs: int = 3
    batch_size: int = 64
    learning_rate: float = 2e-5
    warmup_ratio: float = 0.1
    max_seq_length: int = 512
    # GradCache: the loss still sees all 64 pairs as in-batch negatives, but the encoder
    # runs 16 texts at a time, so 64 x 3 texts of 512 tokens fit on a 16 GB T4.
    mini_batch_size: int = 16
    seed: int = 13
    use_negatives: bool = True


def _query(q: str) -> str:
    return BGE_QUERY_INSTRUCTION + q


def val_evaluator(pairs: list[Pair], passages: list[Passage], name: str = "val"):
    """Retrieve over *all* passages of the validation papers, not just the sampled ones."""
    from sentence_transformers.sentence_transformer.evaluation import (
        InformationRetrievalEvaluator,
    )

    queries = {f"q{i}": _query(p.query) for i, p in enumerate(pairs)}
    corpus = {p.id: p.document for p in passages}
    relevant = {f"q{i}": {p.passage_id} for i, p in enumerate(pairs)}
    return InformationRetrievalEvaluator(
        queries,
        corpus,
        relevant,
        name=name,
        mrr_at_k=[10],
        ndcg_at_k=[10],
        accuracy_at_k=[1, 5, 10],
        precision_recall_at_k=[1, 5, 10],
        show_progress_bar=False,
        write_csv=False,
    )


def train(
    cfg: TrainConfig,
    train_pairs: list[Pair],
    train_passages: list[Passage],
    val_pairs: list[Pair],
    val_passages: list[Passage],
    out_dir: Path,
    max_steps: int = -1,
) -> dict[str, Any]:
    import torch
    from datasets import Dataset
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.sentence_transformer import losses
    from sentence_transformers.sentence_transformer.trainer import SentenceTransformerTrainer
    from sentence_transformers.sentence_transformer.training_args import (
        BatchSamplers,
        SentenceTransformerTrainingArguments,
    )

    by_id = {p.id: p for p in train_passages}
    rows: dict[str, list[str]] = {"anchor": [], "positive": []}
    use_neg = cfg.use_negatives and all(p.negative_id for p in train_pairs)
    if use_neg:
        rows["negative"] = []
    for p in train_pairs:
        rows["anchor"].append(_query(p.query))
        rows["positive"].append(by_id[p.passage_id].document)
        if use_neg:
            rows["negative"].append(by_id[p.negative_id].document)
    dataset = Dataset.from_dict(rows)

    model = SentenceTransformer(cfg.base_model)
    model.max_seq_length = cfg.max_seq_length
    evaluator = val_evaluator(val_pairs, val_passages)
    metric = "val_cosine_mrr@10"
    before = evaluator(model)

    cuda = torch.cuda.is_available()
    args = SentenceTransformerTrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=cfg.epochs,
        max_steps=max_steps,
        per_device_train_batch_size=cfg.batch_size,
        learning_rate=cfg.learning_rate,
        warmup_ratio=cfg.warmup_ratio,
        fp16=cuda,
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        eval_strategy="epoch" if max_steps < 0 else "steps",
        eval_steps=None if max_steps < 0 else max_steps,
        save_strategy="epoch" if max_steps < 0 else "steps",
        save_steps=None if max_steps < 0 else max_steps,
        save_total_limit=cfg.epochs + 1,
        load_best_model_at_end=True,
        metric_for_best_model=f"eval_{metric}",
        greater_is_better=True,
        logging_steps=10,
        seed=cfg.seed,
        report_to="none",
    )
    trainer = SentenceTransformerTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        loss=losses.CachedMultipleNegativesRankingLoss(model, mini_batch_size=cfg.mini_batch_size),
        evaluator=evaluator,
    )
    trainer.train()
    after = evaluator(model)
    final = out_dir / "model"
    model.save_pretrained(str(final))

    summary = {
        "config": cfg.__dict__ | {"hard_negatives_used": use_neg, "max_steps": max_steps},
        "n_train_pairs": len(train_pairs),
        "n_val_queries": len(val_pairs),
        "n_val_corpus": len(val_passages),
        "device": "cuda" if cuda else "cpu",
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "val_before": {k: round(v, 4) for k, v in before.items()},
        "val_after_best": {k: round(v, 4) for k, v in after.items()},
        "selection_metric": metric,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "log_history": trainer.state.log_history,
        "model_dir": str(final),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    return summary
