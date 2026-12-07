"""Evaluation: the committed result files, shown as they are. Nothing here is recomputed."""

from pathlib import Path

import streamlit as st
from common import RESULTS_DIR, fmt_ci, fmt_ms, open_trace, source

from paperrag.eval import browse

st.header("Evaluation")
st.caption(
    "Every number comes from a result file in the repository, named under each table. "
    "Confidence intervals are bootstrap 95%. 未測 = not measured."
)
runs = browse.list_runs(RESULTS_DIR)
if not runs:
    st.error(f"No results under {RESULTS_DIR}.")
    st.stop()


def rel(path) -> str:
    return str(Path(path).resolve().relative_to(RESULTS_DIR.resolve().parent))


def of_kind(kind: str, agent: bool | None = None) -> list[dict]:
    return [r for r in runs if r["kind"] == kind and (agent is None or r["agent"] == agent)]


tab_ret, tab_ans, tab_agent, tab_ft = st.tabs(
    ["Retrieval", "Answers", "Agent vs plain RAG", "Fine-tuning"]
)

with tab_ret:
    rruns = of_kind("retrieval")
    run = st.selectbox("Run", [r["path"] for r in rruns], format_func=lambda p: p.split("/")[-1])
    qtype = st.radio("Questions", ["all", "single", "comparison"], horizontal=True)
    rows = browse.retrieval_table(run, None if qtype == "all" else qtype)
    st.dataframe(
        [
            {
                "chunking": r["chunking"],
                "retrieval": r["retrieval"],
                "n": r["n"],
                **{
                    m: f"{r[m]:.3f} ({r[m + ' CI'][0]:.2f}–{r[m + ' CI'][1]:.2f})"
                    for m in browse.METRICS
                },
                "p50 / p95": f"{fmt_ms(r['p50 ms'])} / {fmt_ms(r['p95 ms'])}",
            }
            for r in rows
        ],
        hide_index=True,
        height=36 * (len(rows) + 1) + 3,  # all rows, no inner scrollbar
    )
    source(rel(run) + "/metrics.json")
    cal = browse.refusal_calibration(run)
    if cal:
        with st.expander("Refusal threshold calibration"):
            st.json(cal, expanded=1)

with tab_ans:
    aruns = of_kind("answer")
    run = st.selectbox(
        "Run",
        [r["path"] for r in aruns],
        format_func=lambda p: p.split("/")[-1] + ("  (agent)" if p.endswith("-agent") else ""),
        key="answer_run",
    )
    s = browse.answer_summary(run)
    if not s["complete"]:
        st.warning(
            f"Incomplete run: no answer for {s['missing_answers'] or '–'}, "
            f"not judged {s['unjudged'] or '–'}. Those questions are 未測."
        )
    st.dataframe(
        [{"metric": r["metric"], **{g: fmt_ci(r[g]) for g in s["groups"]}} for r in s["metrics"]],
        hide_index=True,
    )
    c1, c2 = st.columns(2)
    c1.dataframe(
        [
            {"latency": k, "p50": fmt_ms(v[0]), "p95": fmt_ms(v[1]), "n": v[2]}
            for k, v in s["latency"].items()
        ],
        hide_index=True,
    )
    gen, judge = s["usage"]["generator_tokens"] or {}, s["usage"]["judge_tokens"] or {}
    c2.dataframe(
        [
            {
                "": "generator",
                "calls": gen.get("calls"),
                "tokens in": gen.get("input"),
                "tokens out": gen.get("output"),
                "cost": s["usage"]["generator_cost_usd"],
            },
            {
                "": "judge",
                "calls": judge.get("calls"),
                "tokens in": judge.get("input"),
                "tokens out": judge.get("output"),
                "cost": s["usage"]["judge_cost_usd"],
            },
        ],
        hide_index=True,
        column_config={"cost": st.column_config.NumberColumn("cost (USD; empty = not priced)")},
    )
    source(rel(run) + "/metrics.json")

    st.markdown("**Per question**")
    pq = browse.per_question(run)
    f1, f2 = st.columns(2)
    outcomes = sorted({r["outcome"] for r in pq})
    pick_out = f1.multiselect("Outcome", outcomes, default=outcomes)
    types = sorted({r["type"] for r in pq})
    pick_type = f2.multiselect("Type", types, default=types)
    shown = [r for r in pq if r["outcome"] in pick_out and r["type"] in pick_type]
    event = st.dataframe(
        [
            {
                k: r[k]
                for k in (
                    "id",
                    "type",
                    "outcome",
                    "evidence_recall",
                    "faithfulness",
                    "latency_ms",
                    "input_tokens",
                    "question",
                )
            }
            for r in shown
        ],
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key=f"pq-{run}",
        column_config={
            "latency_ms": st.column_config.NumberColumn("latency (ms)", format="%.0f"),
            "evidence_recall": st.column_config.NumberColumn(format="%.2f"),
            "faithfulness": st.column_config.NumberColumn(format="%.2f"),
        },
    )
    source(rel(run) + "/per_question.jsonl")
    if event.selection.rows:
        r = shown[event.selection.rows[0]]
        st.markdown(f"**{r['id']}** {r['question']}")
        c1, c2 = st.columns(2)
        c1.markdown("Answer")
        c1.write(r["answer"])
        c2.markdown("Reference")
        c2.write(r["reference"] or "– (unanswerable)")
        if r["judge_reason"]:
            st.caption(f"Judge ({r['outcome']}): {r['judge_reason']}")
        if Path(run, "traces").is_dir():
            for t in browse.eval_traces(run):
                if t["question"] == r["question"]:
                    open_trace(t["run_id"], eval_run=Path(run).name)

with tab_agent:
    st.caption(
        "Same generator, judge and scoring. The agent prompt was tuned on the dev comparison "
        "questions only; test questions were run once, after the prompt was final."
    )
    base = of_kind("answer", agent=False)
    agent_runs = of_kind("answer", agent=True)
    if not base or not agent_runs:
        st.info("未測: no agent run in results/answer.")
    else:
        b = st.selectbox("Plain RAG run", [r["path"] for r in base], format_func=rel)
        a = st.selectbox("Agent run", [r["path"] for r in agent_runs], format_func=rel)
        rows = browse.compare_runs(b, a)
        st.dataframe(rows, hide_index=True)
        names = [Path(b).name, Path(a).name]
        counts = {
            n: {
                o: sum(1 for r in rows if r[n] == o)
                for o in ("correct", "partial", "incorrect", "refused", "error", "missing")
            }
            for n in names
        }
        st.dataframe(
            [
                {"run": ("plain RAG " if n == names[0] else "agent ") + n, **c}
                for n, c in counts.items()
            ],
            hide_index=True,
        )
        source(f"{rel(b)}/per_question.jsonl, {rel(a)}/per_question.jsonl")
        st.caption(f"{len(rows)} questions: too few for a significant difference.")

with tab_ft:
    fruns = [r for r in of_kind("finetune") if r["has_compare"]]
    if not fruns:
        st.info("未測: no fine-tuning comparison in results/finetune.")
    else:
        c = browse.finetune_comparison(fruns[0]["path"])
        configs = sorted({r["config"] for r in c["rows"]})
        metrics = sorted({r["metric"] for r in c["rows"]})
        f1, f2 = st.columns(2)
        pick_cfg = f1.multiselect("Config", configs, default=[x for x in configs if "dense" in x])
        pick_m = f2.multiselect("Metric", metrics, default=["mrr@10", "recall@10"])
        st.dataframe(
            [
                r | {"diff CI": f"{r['diff CI'][0]:+.3f} to {r['diff CI'][1]:+.3f}"}
                for r in c["rows"]
                if r["config"] in pick_cfg and r["metric"] in pick_m
            ],
            hide_index=True,
            column_config={"diff": st.column_config.NumberColumn(format="%+.4f")},
        )
        st.caption(
            f"{c['method']}. 'better' / 'worse' = questions where the fine-tuned model scored "
            "higher / lower. A CI that contains 0 is not a significant difference."
        )
        source(f"{rel(c['source'])} (base: {c['base_run']})")
