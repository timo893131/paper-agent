"""Streamlit UI, a thin client of the API.

Tabs: Ask (streamed answer with citations to paper and page, retrieved passages, latency,
tokens and cost), Papers (index arXiv papers), Retrieval (compare BM25 / dense / hybrid /
reranked rankings for a query). Stage 6 adds the Agent, Evaluation and Traces pages.
"""

from __future__ import annotations

import json
import os
import re

import httpx
import streamlit as st

API_URL = os.environ.get("PAPERRAG_API_URL", "http://localhost:8000")

st.set_page_config(page_title="paperrag", layout="wide")
st.title("paperrag")
st.caption("Ask questions about arXiv papers. Every claim cites the paper and page it came from.")


def api(method: str, path: str, **kwargs):
    r = httpx.request(method, f"{API_URL}{path}", timeout=kwargs.pop("timeout", 30), **kwargs)
    r.raise_for_status()
    return r.json()


def sse(path: str, payload: dict):
    """Yield (event, data) from a server-sent event stream."""
    with httpx.stream("POST", f"{API_URL}{path}", json=payload, timeout=180) as response:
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
    return "unknown (no price on file)" if cost is None else f"${cost:.6f}"


# ---- sidebar --------------------------------------------------------------------------
with st.sidebar:
    st.subheader("Status")
    try:
        ready = api("GET", "/health/ready", timeout=5)
        cfg = api("GET", "/v1/config", timeout=5)
        st.write(f"Services: **{ready['status']}** · models: **{ready.get('models', '?')}**")
        for name, state in ready["checks"].items():
            st.write(f"- {name}: {state}")
        st.write(f"LLM: `{cfg['llm_provider']}` / `{cfg['llm_model']}`")
        st.write(f"Embedding: `{cfg['embedding_model']}`")
        st.write(f"Reranker: `{cfg['reranker_model']}`")
    except httpx.HTTPError as exc:
        st.error(f"API unreachable at {API_URL}: {exc}")
        st.stop()

    try:
        papers = api("GET", "/v1/papers")["papers"]
    except httpx.HTTPError:
        papers = []
    st.subheader("Settings")
    strategies = cfg["index_strategies"]
    strategy = st.selectbox("Chunking", strategies, index=strategies.index(cfg["chunk_strategy"]))
    mode = st.selectbox("Retrieval", ["hybrid", "dense", "bm25"])
    rerank = st.toggle("Cross-encoder rerank", value=True)
    scope = st.multiselect(
        "Limit to papers",
        [p["arxiv_id"] for p in papers],
        format_func=lambda i: next(
            f"{p['title'][:50]} ({i})" for p in papers if p["arxiv_id"] == i
        ),
    )

ask_tab, papers_tab, retrieval_tab = st.tabs(["Ask", "Papers", "Retrieval"])

# ---- Ask --------------------------------------------------------------------------------
with ask_tab:
    if not papers:
        st.info("No papers indexed yet. Add some in the Papers tab (e.g. 2005.11401v4).")
    question = st.chat_input("Ask about the indexed papers")
    if question:
        st.chat_message("user").write(question)
        state: dict = {"citations": [], "invalid": []}

        def tokens():
            payload = {
                "question": question,
                "mode": mode,
                "rerank": rerank,
                "strategy": strategy,
                "arxiv_ids": scope or None,
            }
            for event, data in sse("/v1/ask", payload):
                if event == "token":
                    yield data["text"]
                elif event == "citations":
                    state["citations"], state["invalid"] = data["citations"], data["invalid"]
                else:
                    state[event] = data

        with st.chat_message("assistant"):
            placeholder = st.empty()
            streamed = "".join(placeholder.write_stream(tokens()) or "")
            done = state.get("done", {})
            if "refusal" in state:
                placeholder.warning(state["refusal"]["message"])
                reason = state["refusal"]["reason"]
                st.caption(f"Refused ({reason}).")
            elif "error" in state:
                placeholder.error(state["error"]["message"])
            else:
                answer = done.get("answer", streamed)
                by_label = {c["label"]: c for c in state["citations"]}

                def label(m: re.Match) -> str:
                    c = by_label.get(m.group(1))
                    return f"**[{m.group(1)}: {c['arxiv_id']} {pages(c)}]**" if c else ""

                placeholder.markdown(re.sub(r"\[(S\d+)\]", label, answer))
                if state["invalid"]:
                    st.caption(
                        f"Removed citations to sources that do not exist: {state['invalid']}"
                    )

            if state["citations"]:
                st.markdown("**Sources**")
                for c in state["citations"]:
                    with st.expander(
                        f"[{c['label']}] {c['title']} — arXiv:{c['arxiv_id']}, {pages(c)}"
                        + (f", {c['section']}" if c["section"] else "")
                    ):
                        st.write(c["text"])
                        st.caption(f"chunk {c['chunk_id']} · reranker score {c['score']}")

            if done:
                usage = done.get("usage") or {}
                timing = done.get("retrieval_ms", {})
                st.caption(
                    " · ".join(
                        x
                        for x in (
                            f"model {done['model']}" if "model" in done else None,
                            f"total {done['latency_ms']} ms",
                            f"first token {done['first_token_ms']} ms"
                            if done.get("first_token_ms")
                            else None,
                            "retrieval " + ", ".join(f"{k} {v}" for k, v in timing.items()),
                            "tokens in {} / out {}".format(
                                usage.get("input_tokens"), usage.get("output_tokens")
                            )
                            if usage
                            else None,
                            f"cost {fmt_cost(done.get('cost_usd'))}" if "model" in done else None,
                        )
                        if x
                    )
                )
            retrieval = state.get("retrieval")
            if retrieval:
                with st.expander(f"Retrieved passages ({len(retrieval['hits'])})"):
                    st.dataframe(
                        [
                            {
                                "rank": h["rank"],
                                "score": h["score"],
                                "first-stage rank": h["first_stage_rank"],
                                "paper": h["arxiv_id"],
                                "pages": pages(h),
                                "section": h["section"],
                                "preview": h["preview"],
                            }
                            for h in retrieval["hits"]
                        ],
                        hide_index=True,
                    )

# ---- Papers -----------------------------------------------------------------------------
with papers_tab:
    with st.form("ingest"):
        raw = st.text_input(
            "arXiv ids (comma or space separated; pin a version like 2005.11401v4)",
            placeholder="2005.11401v4 2004.04906v3",
        )
        force = st.checkbox("Re-index even if already indexed")
        if st.form_submit_button("Download and index") and raw.strip():
            ids = [x for x in re.split(r"[\s,]+", raw.strip()) if x]
            with st.spinner(f"Indexing {len(ids)} paper(s)…"):
                try:
                    res = api(
                        "POST", "/v1/papers", json={"arxiv_ids": ids, "force": force}, timeout=900
                    )
                    for r in res["results"]:
                        msg = (
                            f"{r['status']}: {r['arxiv_id']}v{r['version']} "
                            f"{r['title']} ({r['seconds']} s)"
                        )
                        (st.error if r["status"] == "error" else st.success)(
                            msg + (f" — {r['error']}" if r["error"] else "")
                        )
                except httpx.HTTPStatusError as exc:
                    st.error(exc.response.text)
    if papers:
        st.dataframe(
            [
                {
                    "arXiv": f"{p['arxiv_id']}v{p['version']}",
                    "title": p["title"],
                    "published": p["published"],
                    "pages": p["n_pages"],
                    **{f"chunks ({k})": v for k, v in p["chunks"].items()},
                    "url": p["url"],
                }
                for p in papers
            ],
            hide_index=True,
            column_config={"url": st.column_config.LinkColumn("link")},
        )

# ---- Retrieval --------------------------------------------------------------------------
with retrieval_tab:
    st.write("Compare first-stage retrievers and the reranker for one query (no LLM call).")
    q = st.text_input("Query", key="retrieval_query")
    if q:
        cols = st.columns(4)
        variants = [
            ("BM25", "bm25", False),
            ("Dense", "dense", False),
            ("Hybrid (RRF)", "hybrid", False),
            ("Hybrid + rerank", "hybrid", True),
        ]
        for col, (name, m, rr) in zip(cols, variants, strict=True):
            res = api(
                "POST",
                "/v1/search",
                json={
                    "query": q,
                    "k": 5,
                    "mode": m,
                    "rerank": rr,
                    "strategy": strategy,
                    "arxiv_ids": scope or None,
                },
            )
            with col:
                st.markdown(f"**{name}**")
                st.caption(", ".join(f"{k} {v}" for k, v in res["timings_ms"].items()))
                for h in res["hits"]:
                    st.markdown(f"{h['rank']}. `{h['score']:.3f}` {h['arxiv_id']} {pages(h)}")
                    st.caption(h["preview"][:160])
