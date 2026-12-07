"""Traces: the API's query log (every question and agent run) and the traces stored with
evaluation runs, step by step."""

import httpx
import streamlit as st
from common import RESULTS_DIR, api, api_ok, fmt_k, fmt_ms, render_trace, source

from paperrag.eval import browse

st.header("Traces")
target = st.session_state.pop("trace_target", None)
if target is None and "run" in st.query_params:  # shareable link: ?run=<id>[&eval=<run>]
    target = {"run_id": st.query_params["run"], "eval_run": st.query_params.get("eval")}

LIVE, EVAL = "Query log (API)", "Evaluation runs"
sources = [LIVE, EVAL] if api_ok() else [EVAL]
default = EVAL if (target and target.get("eval_run")) or not api_ok() else LIVE
src = st.radio("Source", sources, index=sources.index(default), horizontal=True)


def pick(rows: list[dict], key: str) -> str | None:
    """Table of runs; returns the selected run id."""
    if not rows:
        return None
    event = st.dataframe(
        [
            {
                "run": r["run_id"],
                "kind": r["kind"],
                "started": r["started_at"],
                "status": r["status"],
                "question": r["question"],
                "latency": fmt_ms(r["latency_ms"]),
                "LLM calls": r["llm_calls"],
                "tokens in": r["input_tokens"],
                "tokens out": r["output_tokens"],
                "429s": r["rate_limited"],
            }
            for r in rows
        ],
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key=key,
        column_config={"question": st.column_config.TextColumn(width="large")},
    )
    selected = event.selection.rows
    return rows[selected[0]]["run_id"] if selected else None


if src == LIVE:
    stats = api("GET", "/v1/traces/stats")
    by_kind = stats["by_kind"]
    if not by_kind:
        st.info("No questions yet. Ask something on the Ask or Agent page.")
    for kind, s in by_kind.items():
        st.markdown(f"**{kind}** (last {s['runs']} runs)")
        c = st.columns(6)
        c[0].metric(
            "OK / refused / error",
            " / ".join(str(s["status"].get(k, 0)) for k in ("answered", "refused", "error")),
        )
        c[1].metric("Answered p50", fmt_ms(s["answered_latency_ms_p50"]))
        c[2].metric("Answered p95", fmt_ms(s["answered_latency_ms_p95"]))
        c[3].metric(
            "Tokens in",
            fmt_k(s["input_tokens"]),
            help=f"in {s['input_tokens']:,} / out {s['output_tokens']:,}",
        )
        c[4].metric(
            "Cost (USD)",
            "–" if s["cost_usd"] is None else f"{s['cost_usd']:.4f}",
            help="– = at least one call used a model without a price (never estimated)",
        )
        c[5].metric(
            "Rate-limited runs",
            f"{s['runs_rate_limited']} of {s['runs_with_http_stats']}",
            help="Runs where the provider answered 429 at least once (only runs that "
            "recorded HTTP attempts are counted).",
        )
    f1, f2, f3 = st.columns(3)
    kind = f1.selectbox("Kind", ["all", "ask", "agent"])
    status = f2.selectbox("Status", ["all", "answered", "refused", "error"])
    limit = f3.number_input("Show", 10, 500, 50, step=10)
    params = {"limit": int(limit)}
    if kind != "all":
        params["kind"] = kind
    if status != "all":
        params["status"] = status
    rows = api("GET", "/v1/traces", params=params)["runs"]
    run_id = pick(rows, "live") or (target or {}).get("run_id")
    if run_id:
        st.divider()
        try:
            render_trace(api("GET", f"/v1/traces/{run_id}"))
        except httpx.HTTPStatusError:
            st.error(f"No run {run_id}.")
else:
    runs = [r for r in browse.list_runs(RESULTS_DIR) if r["has_traces"]]
    if not runs:
        st.info(f"No evaluation run with traces under {RESULTS_DIR}.")
        st.stop()
    names = [r["run_id"] for r in runs]
    want = (target or {}).get("eval_run")
    run = st.selectbox("Evaluation run", names, index=names.index(want) if want in names else 0)
    path = RESULTS_DIR / "answer" / run
    source(path.relative_to(RESULTS_DIR.parent) / "traces")
    rows = browse.eval_traces(path)
    st.caption(
        f"{len(rows)} traces. A question that hit the provider's daily token limit and was "
        "resumed later has more than one trace; the failed one is kept."
    )
    run_id = pick(rows, f"eval-{run}") or (target or {}).get("run_id")
    if run_id:
        st.divider()
        render_trace(browse.eval_trace(path, run_id))
