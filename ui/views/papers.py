"""Papers: download, parse, chunk and index arXiv papers; list what is indexed."""

import re

import httpx
import streamlit as st
from common import api, require_api

st.header("Papers")
require_api()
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

papers = api("GET", "/v1/papers")["papers"]
st.caption(f"{len(papers)} papers indexed.")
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
