"""Agent: multi-step tool calling over the index, with every step shown as it happens."""

import httpx
import streamlit as st
from common import api, fmt_cost, fmt_ms, open_trace, render_answer, require_api, sse, step_summary

st.header("Agent")
st.caption(
    "The model decides what to do next: list papers, search each paper, search arXiv, "
    "index a new paper. Best for questions that compare several papers; "
    "costs several model calls per question."
)
require_api()
try:
    papers = api("GET", "/v1/papers")["papers"]
except httpx.HTTPError:
    papers = []

with st.form("agent"):
    question = st.text_area(
        "Question",
        placeholder="How do DPR and unsupervised Contriever compare with BM25?",
        height=80,
    )
    c1, c2, c3 = st.columns([3, 1, 1])
    scope = c1.multiselect(
        "Limit to papers (optional)",
        [p["arxiv_id"] for p in papers],
        format_func=lambda i: next(
            f"{p['title'][:45]} ({i})" for p in papers if p["arxiv_id"] == i
        ),
    )
    max_steps = c2.number_input("Max model calls", 1, 20, 8)
    allow_ingest = c3.toggle("May index new papers", value=False)
    submitted = st.form_submit_button("Run")

if submitted and question.strip():
    payload = {
        "question": question,
        "arxiv_ids": scope or None,
        "max_steps": int(max_steps),
        "allow_ingest": allow_ingest,
    }
    done = None
    with st.status("Running…", expanded=True) as status:
        for event, data in sse("/v1/agent/runs", payload, timeout=600):
            if event == "step":
                icon = {"llm": "model", "tool": "tool"}.get(data["kind"], data["kind"])
                st.markdown(
                    f"`{data['index']}` **{icon}** `{data['name']}` — {step_summary(data)} "
                    f"· {fmt_ms(data['latency_ms'])}"
                )
            elif event == "error":
                st.error(data["message"])
            elif event == "done":
                done = data
        if done:
            label = {"answered": "Answered", "refused": "Refused", "error": "Failed"}
            state = "error" if done["status"] == "error" else "complete"
            status.update(
                label=f"{label.get(done['status'], done['status'])} in "
                f"{fmt_ms(done['latency_ms'])}, {len(done['steps'])} steps",
                state=state,
                expanded=False,
            )
    if done:
        totals = done["totals"]
        if done["status"] == "answered":
            render_answer(done["answer"], done["citations"], done["invalid_citations"])
        elif done["status"] == "refused":
            st.warning(done["answer"] or "Not enough evidence in the indexed papers.")
        else:
            st.error(done.get("error"))
        st.caption(
            f"{totals['llm_calls']} model calls · {totals['tool_calls']} tool calls · "
            f"tokens in {totals['input_tokens']:,} / out {totals['output_tokens']:,} · "
            f"cost {fmt_cost(totals['cost_usd'])}"
            + (" · budget exhausted" if done.get("budget_exhausted") else "")
        )
        open_trace(done["run_id"])
