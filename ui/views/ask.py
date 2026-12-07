"""Ask: one retrieval, one streamed LLM answer with citations to paper and page."""

import streamlit as st
from common import (
    fmt_cost,
    fmt_ms,
    open_trace,
    pages,
    render_answer,
    require_api,
    retrieval_settings,
    sse,
)

st.header("Ask")
st.caption(
    "Hybrid retrieval (BM25 + dense) → cross-encoder rerank → one LLM call. "
    "Refuses when the best passage scores below the calibrated threshold."
)
require_api()
settings = retrieval_settings()
if not settings["papers"]:
    st.info("No papers indexed yet. Add some on the Papers page (e.g. 2005.11401v4).")

question = st.chat_input("Ask about the indexed papers")
if question:
    st.chat_message("user").write(question)
    state: dict = {"citations": [], "invalid": []}

    def tokens():
        payload = {
            "question": question,
            "mode": settings["mode"],
            "rerank": settings["rerank"],
            "strategy": settings["strategy"],
            "arxiv_ids": settings["scope"] or None,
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
        placeholder.empty()
        if "refusal" in state:
            st.warning(state["refusal"]["message"])
            st.caption(f"Refused ({state['refusal']['reason']}).")
        elif "error" in state:
            st.error(state["error"]["message"])
        else:
            render_answer(done.get("answer", streamed), state["citations"], state["invalid"])

        if done:
            usage = done.get("usage") or {}
            http = done.get("http") or {}
            parts = [
                f"model {done['model']}" if "model" in done else None,
                f"total {fmt_ms(done['latency_ms'])}",
                f"first token {fmt_ms(done['first_token_ms'])}"
                if done.get("first_token_ms")
                else None,
                "retrieval "
                + ", ".join(f"{k} {v}" for k, v in (done.get("retrieval_ms") or {}).items()),
                f"tokens in {usage.get('input_tokens')} / out {usage.get('output_tokens')}"
                if usage
                else None,
                f"cost {fmt_cost(done.get('cost_usd'))}" if "model" in done else None,
                f"{http['attempts'] - 1} retries ({fmt_ms(http['retry_wait_ms'])})"
                if http.get("attempts", 1) > 1
                else None,
            ]
            st.caption(" · ".join(p for p in parts if p))
            if done.get("run_id"):
                open_trace(done["run_id"])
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
