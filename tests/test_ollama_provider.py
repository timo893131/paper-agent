import json

import httpx
import ollama

from paperrag.llm import Message, ToolSpec
from paperrag.llm.ollama_provider import OllamaProvider
from tests.conftest import Recorder

SEARCH = ToolSpec(
    "search", "Search papers", {"type": "object", "properties": {"q": {"type": "string"}}}
)


def make(handler):
    client = ollama.Client(host="http://test", transport=httpx.MockTransport(handler))
    return OllamaProvider("llama3.2", client=client)


def test_tool_calls_get_ids_and_results_carry_tool_name():
    rec = Recorder()
    reply = {
        "model": "llama3.2",
        "created_at": "2026-01-01T00:00:00Z",
        "message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "search", "arguments": {"q": "rag"}}}],
        },
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 40,
        "eval_count": 9,
    }

    def handler(request):
        rec.requests.append(request)
        return httpx.Response(200, json=reply)

    llm = make(handler)
    first = llm.complete([Message("user", "q")], tools=[SEARCH])
    assert first.tool_calls[0].id == "call_0" and first.tool_calls[0].arguments == {"q": "rag"}
    assert (first.usage.input_tokens, first.usage.output_tokens) == (40, 9)
    assert rec.body()["tools"][0]["function"]["name"] == "search"

    llm.complete(
        [
            Message("user", "q"),
            first.as_message(),
            Message("tool", "r", tool_call_id="call_0", name="search"),
        ]
    )
    msgs = rec.body()["messages"]
    assert msgs[1]["tool_calls"][0]["function"] == {"name": "search", "arguments": {"q": "rag"}}
    assert msgs[2] == {"role": "tool", "content": "r", "tool_name": "search"}


def test_stream_collects_text_and_counts():
    lines = [
        {
            "model": "llama3.2",
            "created_at": "t",
            "message": {"role": "assistant", "content": "Hi"},
            "done": False,
        },
        {
            "model": "llama3.2",
            "created_at": "t",
            "message": {"role": "assistant", "content": " there"},
            "done": False,
        },
        {
            "model": "llama3.2",
            "created_at": "t",
            "message": {"role": "assistant", "content": ""},
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 5,
            "eval_count": 2,
        },
    ]
    body = "\n".join(json.dumps(x) for x in lines).encode()
    events = list(make(lambda r: httpx.Response(200, content=body)).stream([Message("user", "hi")]))
    assert [e.text for e in events if e.type == "text"] == ["Hi", " there"]
    final = events[-1].response
    assert (final.text, final.usage.input_tokens, final.usage.output_tokens) == ("Hi there", 5, 2)
