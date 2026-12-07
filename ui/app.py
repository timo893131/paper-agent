"""Streamlit UI. Ask, Agent, Papers and Retrieval are thin clients of the API; Traces reads the
API's query log and the traces stored with evaluation runs; Evaluation reads the committed
result files directly, so it works without the API or an LLM key.

Run: `streamlit run ui/app.py` (PAPERRAG_API_URL, PAPERRAG_RESULTS_DIR to override).
"""

from __future__ import annotations

import httpx
import streamlit as st
from common import API_URL, api

st.set_page_config(page_title="paperrag", layout="wide")

with st.sidebar:
    st.markdown("### paperrag")
    st.caption("Questions about arXiv papers, answered with citations to paper and page.")
    try:
        ready = api("GET", "/health/ready", timeout=5)
        cfg = api("GET", "/v1/config", timeout=5)
        st.session_state["api_ok"], st.session_state["config"] = True, cfg
        st.caption(
            f"Services **{ready['status']}** · models **{ready.get('models', '?')}**  \n"
            f"LLM `{cfg['llm_provider']}` / `{cfg['llm_model']}`  \n"
            f"Embedding `{cfg['embedding_model']}`  \n"
            f"Reranker `{cfg['reranker_model']}`"
        )
    except httpx.HTTPError:
        st.session_state["api_ok"] = False
        st.warning(f"API not reachable at {API_URL}. Evaluation still works.")

nav = st.navigation(
    {
        "Use": [
            st.Page("views/ask.py", title="Ask", default=True),
            st.Page("views/agent.py", title="Agent"),
            st.Page("views/papers.py", title="Papers"),
        ],
        "Inspect": [
            st.Page("views/retrieval.py", title="Retrieval"),
            st.Page("views/traces.py", title="Traces"),
            st.Page("views/evaluation.py", title="Evaluation"),
        ],
    }
)
if st.session_state.pop("goto_traces", False):
    st.switch_page("views/traces.py")
nav.run()
