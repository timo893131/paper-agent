"""Markdown tables for the README, generated from result files (numbers are never typed by hand)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .retrieval import CALIBRATION


def _load(run: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    return (
        json.loads((run / "metrics.json").read_text()),
        json.loads((run / "config.json").read_text()),
    )


def _ci(m: dict[str, Any], key: str) -> str:
    lo, hi = m[f"{key}_ci95"]
    return f"{m[key]:.3f} ({lo:.2f}–{hi:.2f})"


def retrieval_tables(run: Path) -> str:
    metrics, cfg = _load(run)
    lines = [
        f"來源：[`{run.as_posix()}/metrics.json`]({run.as_posix()}/metrics.json)"
        f"（commit `{cfg['git_commit']}`，{cfg['n_questions']} 題中的 "
        f"{next(iter(metrics['configs'].values()))['n_questions']} 題有解題，"
        f"括號為 bootstrap 95% CI）",
        "",
        "| 切塊 | 檢索 | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 "
        "| p50 延遲 | p95 延遲 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, m in metrics["configs"].items():
        strategy, variant = name.split("/")
        lines.append(
            f"| {strategy} | {variant} | {_ci(m, 'recall@1')} | {_ci(m, 'recall@5')} | "
            f"{_ci(m, 'recall@10')} | {_ci(m, 'mrr@10')} | {_ci(m, 'ndcg@10')} | "
            f"{m['total_ms_p50']:.0f} ms | {m['total_ms_p95']:.0f} ms |"
        )
    r = metrics["refusal"]
    lines += [
        "",
        f"拒答門檻（{CALIBRATION[0]} + {CALIBRATION[1].name}，"
        f"reranker 最高分 < {r['threshold']} 就拒答；在 dev 半數題目上選定，以下為 test 半數）：",
        "",
        "| 切分 | 無解題正確拒答率 | 有解題誤拒率 | balanced accuracy | 題數（有解／無解） |",
        "| --- | --- | --- | --- | --- |",
    ]
    for split in ("dev", "test"):
        s = r[split]
        lines.append(
            f"| {split} | {s['correct_refusal_rate']:.3f} | {s['false_refusal_rate']:.3f} | "
            f"{s['balanced_accuracy']:.3f} | {s['n_answerable']}／{s['n_unanswerable']} |"
        )
    return "\n".join(lines)


def answer_tables(run: Path) -> str:
    metrics, cfg = _load(run)

    def v(m: dict[str, Any], key: str) -> str:
        x = m[key]
        if x["n"] == 0:
            return "—"
        lo, hi = x["ci95"]
        return f"{x['value']:.3f} ({lo:.2f}–{hi:.2f}, n={x['n']})"

    if not metrics.get("complete", True):
        return (
            f"未完成（{run.as_posix()}：{len(metrics['missing_answers'])} 題未回答、"
            f"{len(metrics['unjudged'])} 題未評分），不列出數字"
        )
    gen = cfg["generator"]
    judge_cfg = cfg.get("judge") or {}
    for resume in cfg.get("resumes", []):  # the settings of the last (re)judging win
        judge_cfg = resume.get("judge") or judge_cfg
    judge = f"`{judge_cfg.get('model', '無')}`"
    if judge_cfg.get("effort"):
        judge += f"（reasoning {judge_cfg['effort']}，輸出上限 {judge_cfg.get('max_tokens')}）"
    lines = [
        f"來源：[`{run.as_posix()}/metrics.json`]({run.as_posix()}/metrics.json)"
        f"（commit `{cfg['git_commit']}`；生成 `{gen['model']}`，judge {judge}；"
        f"拒答門檻 {cfg['refusal_min_score']}）",
        "",
        "| 指標 | 全部 | 單篇 | 跨篇比較 |",
        "| --- | --- | --- | --- |",
    ]
    o, s, c = metrics["overall"], metrics["by_type"]["single"], metrics["by_type"]["comparison"]
    rows = [
        ("有解題誤拒率", "false_refusal_rate"),
        ("正確（judge）", "correct"),
        ("正確或部分正確（judge）", "correct_or_partial"),
        ("忠實度：陳述被其引用來源支持的比例（judge）", "faithfulness"),
        ("引用精確率：引用落在 gold 證據的比例（規則）", "citation_precision"),
        ("證據召回率：gold 證據被引用涵蓋的比例（規則）", "evidence_recall"),
        ("含無效引用的回答比例（規則）", "answers_with_invalid_citations"),
        ("端到端：有解題答對比例（拒答算錯）", "answerable_correct_overall"),
    ]
    for label, key in rows:
        lines.append(f"| {label} | {v(o, key)} | {v(s, key)} | {v(c, key)} |")
    u = metrics["by_type"]["unanswerable"]
    lines += [
        "",
        f"無解題正確拒答率：{v(u, 'correct_refusal_rate')}；"
        f"拒答原因：{json.dumps(o['refusal_reasons'], ensure_ascii=False)}",
        "",
        "| 延遲（p50／p95）與用量 | 數值 |",
        "| --- | --- |",
    ]

    def lat(key: str, label: str) -> str:
        if f"{key}_p50" not in o:
            return f"| {label} | 未測 |"
        p50, p95, n = o[f"{key}_p50"], o[f"{key}_p95"], o[f"{key}_n"]
        return f"| {label}（n={n}） | {p50:.0f} ms／{p95:.0f} ms |"

    lines += [
        lat("retrieval_ms", "檢索（embedding + 搜尋 + rerank）"),
        lat("retrieval_refusal_latency_ms", "檢索層拒答，端到端（不呼叫 LLM）"),
        lat("answered_first_token_ms", "有回答：首 token"),
        lat("answered_llm_ms", "有回答：LLM 呼叫"),
        lat("answered_latency_ms", "有回答：端到端"),
    ]
    for who, label in (("generator", "生成"), ("judge", "judge")):
        t = o[f"{who}_tokens"]
        cost = o[f"{who}_cost_usd"]
        cost_text = "未定價（免費額度，pricing.yaml 無此模型）" if cost is None else f"${cost}"
        lines.append(
            f"| {label} token（{t['calls']} 次呼叫） | 輸入 {t['input']:,}／輸出 {t['output']:,}；"
            f"成本 {cost_text} |"
        )
    if metrics.get("judge_errors"):
        lines.append(f"| judge 解析失敗 | {metrics['judge_errors']} 題（不計入 judge 指標） |")
    return "\n".join(lines)
