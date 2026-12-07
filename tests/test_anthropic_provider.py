import anthropic
import httpx2
import pytest

from paperrag.llm import LLMRefusal, Message, ToolSpec
from paperrag.llm.anthropic_provider import FALLBACK_BETA, AnthropicProvider
from tests.conftest import Recorder, sse

SEARCH = ToolSpec(
    "search", "Search papers", {"type": "object", "properties": {"q": {"type": "string"}}}
)


def message(content, stop_reason="end_turn", model="claude-opus-5-5"):
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 50, "output_tokens": 20, "cache_read_input_tokens": 5},
    }


def make(handler, **kwargs):
    client = anthropic.Anthropic(
        api_key="test",
        base_url="http://test",
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
    )
    return AnthropicProvider("claude-opus-5-5", client=client, **kwargs)


def test_tool_use_round_trip_keeps_thinking_and_merges_results():
    rec = Recorder()
    reply = message(
        [
            {"type": "thinking", "thinking": "", "signature": "sig-1"},
            {"type": "tool_use", "id": "toolu_1", "name": "search", "input": {"q": "rag"}},
            {"type": "tool_use", "id": "toolu_2", "name": "search", "input": {"q": "bm25"}},
        ],
        stop_reason="tool_use",
    )

    def handler(request):
        rec.requests.append(request)
        return httpx2.Response(200, json=reply)

    llm = make(handler, effort="medium")
    first = llm.complete([Message("system", "Cite sources."), Message("user", "q")], tools=[SEARCH])

    assert first.stop_reason == "tool_use"
    assert [c.id for c in first.tool_calls] == ["toolu_1", "toolu_2"]
    assert (first.usage.input_tokens, first.usage.cache_read_tokens) == (50, 5)
    body = rec.body()
    assert body["system"] == "Cite sources."
    assert body["output_config"] == {"effort": "medium"}
    assert body["fallbacks"] == "default"
    assert FALLBACK_BETA in rec.requests[-1].headers["anthropic-beta"]
    assert body["tools"][0]["input_schema"] == SEARCH.parameters
    for forbidden in ("temperature", "top_p", "thinking", "tool_choice"):
        assert forbidden not in body

    llm.complete(
        [
            Message("user", "q"),
            first.as_message(),
            Message("tool", "r1", tool_call_id="toolu_1", name="search"),
            Message("tool", "r2", tool_call_id="toolu_2", name="search"),
        ],
        tools=[SEARCH],
    )
    msgs = rec.body()["messages"]
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    assert msgs[1]["content"][0] == {"type": "thinking", "thinking": "", "signature": "sig-1"}
    assert [r["tool_use_id"] for r in msgs[2]["content"]] == ["toolu_1", "toolu_2"]


def test_fallbacks_can_be_disabled():
    rec = Recorder()

    def handler(request):
        rec.requests.append(request)
        return httpx2.Response(200, json=message([{"type": "text", "text": "ok"}]))

    make(handler, fallbacks=False).complete([Message("user", "q")])
    assert "fallbacks" not in rec.body()
    assert FALLBACK_BETA not in rec.requests[-1].headers.get("anthropic-beta", "")


def test_refusal_raises():
    reply = message([], stop_reason="refusal")
    reply["stop_details"] = {"type": "refusal", "category": "cyber", "explanation": None}
    llm = make(lambda r: httpx2.Response(200, json=reply))
    with pytest.raises(LLMRefusal, match="cyber"):
        llm.complete([Message("user", "q")])


def test_served_by_fallback_model_is_reported():
    reply = message(
        [
            {
                "type": "fallback",
                "from": {"model": "claude-opus-5-5"},
                "to": {"model": "claude-opus-4-8"},
            },
            {"type": "text", "text": "answer"},
        ],
        model="claude-opus-4-8",
    )
    result = make(lambda r: httpx2.Response(200, json=reply)).complete([Message("user", "q")])
    assert result.model == "claude-opus-4-8"
    assert result.text == "answer"


def test_stream_text_and_final_usage():
    body = sse(
        [
            (
                "message_start",
                {
                    "type": "message_start",
                    "message": {**message([]), "usage": {"input_tokens": 50, "output_tokens": 1}},
                },
            ),
            (
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": ""},
                },
            ),
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": "Hel"},
                },
            ),
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": "lo"},
                },
            ),
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            (
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                    "usage": {"output_tokens": 7},
                },
            ),
            ("message_stop", {"type": "message_stop"}),
        ]
    )
    llm = make(
        lambda r: httpx2.Response(200, content=body, headers={"content-type": "text/event-stream"})
    )
    events = list(llm.stream([Message("user", "hi")]))
    assert [e.text for e in events if e.type == "text"] == ["Hel", "lo"]
    final = events[-1].response
    assert (final.text, final.stop_reason, final.usage.output_tokens) == ("Hello", "end", 7)


def test_text_after_tool_results_joins_the_same_user_turn():
    from paperrag.llm import ToolCall

    p = AnthropicProvider("claude-opus-5-5", client=object())
    msgs = [
        Message(role="user", content="q"),
        Message(role="assistant", tool_calls=[ToolCall("t1", "search", {"q": "x"})]),
        Message(role="tool", content="{}", tool_call_id="t1", name="search"),
        Message(role="user", content="answer now"),
    ]
    _, out = p._messages(msgs)
    assert [m["role"] for m in out] == ["user", "assistant", "user"]
    assert [b["type"] for b in out[-1]["content"]] == ["tool_result", "text"]
