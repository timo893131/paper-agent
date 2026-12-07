"""Helpers shared by the UI pages: API calls, SSE, formatting, answer and trace rendering."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import httpx
import streamlit as st

API_URL = os.environ.get("PAPERRAG_API_URL", "http://localhost:8000")
RESULTS_DIR = Path(
    os.environ.get("PAPERRAG_RESULTS_DIR", Path(__file__).resolve().parent.parent / "results")
)


def api(method: str, path: str, **kwargs):
    r = httpx.request(method, f"{API_URL}{path}", timeout=kwargs.pop("timeout", 30), **kwargs)
    r.raise_for_status()
    return r.json()


def api_ok() -> bool:
    return st.session_state.get("api_ok", False)


def require_api() -> None:
    if not api_ok():
        st.error(f"This page needs the API at {API_URL}, which is not reachable.")
        st.stop()


def sse(path: str, payload: dict, timeout: float = 180):
    """Yield (event, data) from a server-sent event stream."""
    with httpx.stream("POST", f"{API_URL}{path}", json=payload, timeout=timeout) as response:
        response.raise_for_status()
        event = None
        for line in response.iter_lines():
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                yield event, json.loads(line.split(":", 1)[1])


def pages(c: dict) -> str:
    a, b = c["page_start"], c["page_end"]
    return f"p.{a}" if a == b else f"pp.{a}–{b}"


def fmt_cost(cost) -> str:
    return "not priced" if cost is None else f"${cost:.6f}"


def fmt_ms(ms) -> str:
    if ms is None:
        return "–"
    return f"{ms / 1000:.1f} s" if ms >= 10_000 else f"{ms:.0f} ms"


def fmt_k(n) -> str:
    """Compact token counts for metric tiles: 31,343 -> 31.3k."""
    if n is None:
        return "–"
    return f"{n / 1000:.1f}k" if n >= 10_000 else f"{n:,}"


def fmt_ci(cell) -> str:
    """(value, [lo, hi], n) -> '0.531 (0.45–0.61, n=82)'; None -> '未測'."""
    if cell is None:
        return "未測"
    value, ci, n = cell
    return f"{value:.3f} ({ci[0]:.2f}–{ci[1]:.2f}, n={n})"


def source(path) -> None:
    st.caption(f"Source: `{path}`")


def render_answer(answer: str, citations: list[dict], invalid: list | None = None) -> None:
    """Answer text with [S1] replaced by paper and page, then the cited passages."""
    by_label = {c["label"]: c for c in citations}

    def label(m: re.Match) -> str:
        c = by_label.get(m.group(1))
        # a code span renders anywhere; bold markers right after a word do not
        return f" `{m.group(1)} · {c['arxiv_id']} {pages(c)}`" if c else ""

    st.markdown(re.sub(r"\[(S\d+)\]", label, answer))
    if invalid:
        st.caption(f"Removed citations to sources that do not exist: {invalid}")
    if citations:
        st.markdown("**Sources**")
        for c in citations:
            with st.expander(
                f"[{c['label']}] {c['title']} — arXiv:{c['arxiv_id']}, {pages(c)}"
                + (f", {c['section']}" if c.get("section") else "")
            ):
                st.write(c["text"])
                st.caption(f"chunk {c['chunk_id']} · reranker score {c['score']}")


def _goto_trace(run_id: str, eval_run: str | None) -> None:
    st.session_state["trace_target"] = {"run_id": run_id, "eval_run": eval_run}
    st.session_state["goto_traces"] = True


def open_trace(run_id: str, eval_run: str | None = None) -> None:
    """Button that opens a run on the Traces page. A callback, because the click reruns the
    page and the result the button sits under (a streamed answer) is not drawn again."""
    st.button(
        f"Open trace {run_id}",
        key=f"open-{run_id}",
        on_click=_goto_trace,
        args=(run_id, eval_run),
    )


def step_summary(s: dict) -> str:
    """One line per step, for live progress and the timeline."""
    if s.get("error"):
        return f"failed: {s['error'][:160]}"
    out = s.get("output") or {}
    if s["kind"] == "llm":
        calls = out.get("tool_calls") or []
        if calls:
            return "calls " + "; ".join(
                f"{c['name']}({', '.join(f'{k}={v!r}' for k, v in c['arguments'].items())})"
                for c in calls
            )
        return "writes the answer" if s["input"].get("tools_offered", True) else "final answer"
    if s["kind"] == "retrieval":
        return f"{len(out.get('passages', []))} passages"
    if "passages" in out:
        labels = [p["label"] for p in out["passages"]]
        return f"{len(labels)} passages" + (f" ({labels[0]}–{labels[-1]})" if labels else "")
    if "papers" in out:
        return f"{len(out['papers'])} papers"
    return ", ".join(f"{k}: {str(v)[:60]}" for k, v in list(out.items())[:3])


def render_trace(t: dict) -> None:
    """Header, totals, step timeline and step details of one trace."""
    totals = t.get("totals") or {}
    st.markdown(f"**{t['question']}**")
    st.caption(
        f"{t.get('kind', 'agent')} · run `{t['run_id']}` · {t['started_at']} · "
        f"{t['provider']} / `{t['model']}`"
    )
    cols = st.columns(6)
    cols[0].metric("Status", t.get("status") or "–")
    cols[1].metric("Latency", fmt_ms(t.get("latency_ms")))
    cols[2].metric("LLM calls", totals.get("llm_calls", 0))
    cols[3].metric("Tool calls", totals.get("tool_calls", 0))
    cols[4].metric(
        "Tokens in / out",
        f"{fmt_k(totals.get('input_tokens', 0))} / {fmt_k(totals.get('output_tokens', 0))}",
        help=f"{totals.get('input_tokens', 0):,} / {totals.get('output_tokens', 0):,}",
    )
    cost = totals.get("cost_usd")
    cols[5].metric(
        "Cost (USD)",
        "–" if cost is None else f"{cost:.4f}",
        help="– = a model without a price in pricing.yaml (never estimated)",
    )
    if totals.get("http_attempts") is not None:
        st.caption(
            f"HTTP attempts {totals['http_attempts']} · rate-limited responses "
            f"{totals['rate_limited']} · time spent retrying {fmt_ms(totals['retry_wait_ms'])}"
        )
    else:
        st.caption("HTTP retries: not recorded for this run (recorded since stage 6).")
    if t.get("budget_exhausted"):
        st.warning("The run hit its budget; the last model call was offered no tools.")

    steps = t.get("steps") or []
    total_ms = sum(s["latency_ms"] for s in steps) or 1.0
    st.dataframe(
        [
            {
                "#": s["index"],
                "kind": s["kind"],
                "name": s["name"],
                "what": step_summary(s),
                "latency": s["latency_ms"],
                "share": s["latency_ms"] / total_ms,
                "tokens in": (s.get("usage") or {}).get("input_tokens"),
                "tokens out": (s.get("usage") or {}).get("output_tokens"),
                "retries": (s["http"]["attempts"] - 1) if s.get("http") else None,
            }
            for s in steps
        ],
        hide_index=True,
        height=36 * (len(steps) + 1) + 3,  # every step, no inner scrollbar
        column_config={
            "latency": st.column_config.NumberColumn("latency (ms)", format="%.0f"),
            "share": st.column_config.ProgressColumn("share of time", min_value=0, max_value=1),
            "what": st.column_config.TextColumn(width="large"),
        },
    )
    for s in steps:
        with st.expander(f"Step {s['index']}: {s['kind']} {s['name']} — {step_summary(s)[:90]}"):
            c1, c2 = st.columns(2)
            c1.markdown("Input")
            c1.json(s.get("input") or {}, expanded=2)
            c2.markdown("Output")
            c2.json(s.get("output") or {}, expanded=2)
            if s.get("http"):
                st.caption(f"HTTP: {s['http']}")
            if s.get("error"):
                st.error(s["error"])

    st.markdown("**Result**")
    if t.get("status") == "answered":
        render_answer(t.get("answer", ""), t.get("citations") or [], t.get("invalid_citations"))
    elif t.get("status") == "refused":
        st.warning(f"Refused ({t.get('refusal_reason')}).")
    elif t.get("error"):
        st.error(t["error"])


def retrieval_settings() -> dict:
    """Sidebar retrieval settings, kept across pages (widget state is dropped when a page
    without the widget runs, so the values are mirrored in plain session keys)."""
    cfg = st.session_state.get("config") or {}
    try:
        papers = api("GET", "/v1/papers")["papers"]
    except httpx.HTTPError:
        papers = []
    saved = st.session_state.setdefault(
        "retrieval_settings",
        {"strategy": cfg.get("chunk_strategy"), "mode": "hybrid", "rerank": True, "scope": []},
    )
    strategies = cfg.get("index_strategies") or [saved["strategy"]]
    known = {p["arxiv_id"] for p in papers}
    with st.sidebar:
        st.markdown("**Retrieval settings**")
        saved["strategy"] = st.selectbox(
            "Chunking",
            strategies,
            index=strategies.index(saved["strategy"]) if saved["strategy"] in strategies else 0,
        )
        modes = ["hybrid", "dense", "bm25"]
        saved["mode"] = st.selectbox("Retrieval", modes, index=modes.index(saved["mode"]))
        saved["rerank"] = st.toggle("Cross-encoder rerank", value=saved["rerank"])
        saved["scope"] = st.multiselect(
            "Limit to papers",
            sorted(known),
            default=[i for i in saved["scope"] if i in known],
            format_func=lambda i: next(
                f"{p['title'][:50]} ({i})" for p in papers if p["arxiv_id"] == i
            ),
        )
    return saved | {"papers": papers}
