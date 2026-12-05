"""Streamlit UI. Stage 1: service status and a streaming chat against the API.

Later stages add the Ask (citations), Agent steps, Evaluation and Traces pages.
"""

import json
import os

import httpx
import streamlit as st

API_URL = os.environ.get("PAPERRAG_API_URL", "http://localhost:8000")

st.set_page_config(page_title="paperrag", layout="wide")
st.title("paperrag")

with st.sidebar:
    st.subheader("Service status")
    try:
        ready = httpx.get(f"{API_URL}/health/ready", timeout=5).json()
        cfg = httpx.get(f"{API_URL}/v1/config", timeout=5).json()
        st.write(f"API: **{ready['status']}**")
        for name, state in ready["checks"].items():
            st.write(f"- {name}: {state}")
        st.write(f"LLM: `{cfg['llm_provider']}` / `{cfg['llm_model']}`")
    except httpx.HTTPError as exc:
        st.error(f"API unreachable at {API_URL}: {exc}")


def stream_chat(prompt: str, sink: dict):
    """Yield text tokens from the SSE stream; put the final `done` payload in sink."""
    with httpx.stream(
        "POST",
        f"{API_URL}/v1/chat",
        json={"messages": [{"role": "user", "content": prompt}]},
        timeout=120,
    ) as response:
        event = None
        for line in response.iter_lines():
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data = json.loads(line.split(":", 1)[1])
                if event == "token":
                    yield data["text"]
                elif event == "done":
                    sink["done"] = data
                elif event == "error":
                    sink["error"] = data["message"]


st.subheader("LLM check")
prompt = st.chat_input("Ask the configured model something")
if prompt:
    st.chat_message("user").write(prompt)
    sink: dict = {}
    with st.chat_message("assistant"):
        st.write_stream(stream_chat(prompt, sink))
    if "error" in sink:
        st.error(sink["error"])
    if "done" in sink:
        st.caption(
            "model {model} · {latency_ms} ms · in {inp} / out {out} tokens · cost {cost}".format(
                model=sink["done"]["model"],
                latency_ms=sink["done"]["latency_ms"],
                inp=sink["done"]["usage"]["input_tokens"],
                out=sink["done"]["usage"]["output_tokens"],
                cost=sink["done"]["cost_usd"],
            )
        )
