"""Retrieval: the same query through BM25, dense, hybrid and hybrid + rerank (no LLM call)."""

import streamlit as st
from common import api, pages, require_api, retrieval_settings

st.header("Retrieval")
st.caption("Compare first-stage retrievers and the reranker for one query. No LLM call.")
require_api()
settings = retrieval_settings()
q = st.text_input("Query", key="retrieval_query")
if q:
    variants = [
        ("BM25", "bm25", False),
        ("Dense", "dense", False),
        ("Hybrid (RRF)", "hybrid", False),
        ("Hybrid + rerank", "hybrid", True),
    ]
    for col, (name, mode, rerank) in zip(st.columns(4), variants, strict=True):
        res = api(
            "POST",
            "/v1/search",
            json={
                "query": q,
                "k": 5,
                "mode": mode,
                "rerank": rerank,
                "strategy": settings["strategy"],
                "arxiv_ids": settings["scope"] or None,
            },
        )
        with col:
            st.markdown(f"**{name}**")
            st.caption(", ".join(f"{k} {v}" for k, v in res["timings_ms"].items()))
            for h in res["hits"]:
                st.markdown(f"{h['rank']}. `{h['score']:.3f}` {h['arxiv_id']} {pages(h)}")
                st.caption(h["preview"][:160])
