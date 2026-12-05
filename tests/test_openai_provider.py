import httpx2
import openai

from paperrag.llm import Message, ToolCall, ToolSpec
from paperrag.llm.openai_provider import OpenAIProvider
from tests.conftest import Recorder, sse

SEARCH = ToolSpec(
    "search", "Search papers", {"type": "object", "properties": {"q": {"type": "string"}}}
)

TOOL_RESPONSE = {
    "id": "resp_1",
    "object": "response",
    "created_at": 0,
    "model": "gpt-6-luna",
    "status": "completed",
    "output": [
        {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "enc"},
        {
            "type": "function_call",
            "id": "fc_1",
            "call_id": "call_1",
            "name": "search",
            "arguments": '{"q": "dense retrieval"}',
            "status": "completed",
        },
    ],
    "usage": {
        "input_tokens": 120,
        "input_tokens_details": {"cached_tokens": 20},
        "output_tokens": 30,
        "output_tokens_details": {"reasoning_tokens": 12},
        "total_tokens": 150,
    },
    "parallel_tool_calls": True,
    "tool_choice": "auto",
    "tools": [],
}


def make(handler, **kwargs):
    client = openai.OpenAI(
        api_key="test",
        base_url="http://test/v1",
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
    )
    return OpenAIProvider("gpt-6-luna", client=client, **kwargs)


def test_tool_call_round_trip_replays_reasoning_items():
    rec = Recorder()

    def handler(request):
        rec.requests.append(request)
        return httpx2.Response(200, json=TOOL_RESPONSE)

    llm = make(handler, effort="low")
    first = llm.complete(
        [Message("system", "Be brief."), Message("user", "find RAG papers")], tools=[SEARCH]
    )

    assert first.stop_reason == "tool_use"
    assert first.tool_calls == [ToolCall("call_1", "search", {"q": "dense retrieval"})]
    assert (first.usage.input_tokens, first.usage.cache_read_tokens, first.usage.output_tokens) == (
        100,
        20,
        30,
    )
    body = rec.body()
    assert rec.requests[-1].url.path == "/v1/responses"
    assert body["instructions"] == "Be brief."
    assert body["store"] is False
    assert body["reasoning"] == {"effort": "low"}
    assert body["tools"][0]["type"] == "function" and body["tools"][0]["name"] == "search"
    assert "temperature" not in body

    # Second turn: reasoning + function_call items go back unchanged, then the tool output.
    llm.complete(
        [
            Message("user", "find RAG papers"),
            first.as_message(),
            Message("tool", "3 papers found", tool_call_id="call_1", name="search"),
        ],
        tools=[SEARCH],
    )
    items = rec.body()["input"]
    assert [i.get("type", i.get("role")) for i in items] == [
        "user",
        "reasoning",
        "function_call",
        "function_call_output",
    ]
    assert items[1]["encrypted_content"] == "enc"
    assert items[3] == {
        "type": "function_call_output",
        "call_id": "call_1",
        "output": "3 papers found",
    }


def test_stream_yields_text_then_final_usage():
    completed = {
        **TOOL_RESPONSE,
        "output": [
            {
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "Hello there", "annotations": []}],
            }
        ],
    }
    body = sse(
        [
            (
                "response.output_text.delta",
                {
                    "type": "response.output_text.delta",
                    "delta": "Hello",
                    "item_id": "msg_1",
                    "output_index": 0,
                    "content_index": 0,
                    "sequence_number": 1,
                    "logprobs": [],
                },
            ),
            (
                "response.output_text.delta",
                {
                    "type": "response.output_text.delta",
                    "delta": " there",
                    "item_id": "msg_1",
                    "output_index": 0,
                    "content_index": 0,
                    "sequence_number": 2,
                    "logprobs": [],
                },
            ),
            (
                "response.completed",
                {"type": "response.completed", "response": completed, "sequence_number": 3},
            ),
        ]
    )
    llm = make(
        lambda r: httpx2.Response(200, content=body, headers={"content-type": "text/event-stream"})
    )

    events = list(llm.stream([Message("user", "hi")]))

    assert [e.text for e in events if e.type == "text"] == ["Hello", " there"]
    assert events[-1].type == "done"
    assert events[-1].response.text == "Hello there"
    assert events[-1].response.usage.output_tokens == 30
