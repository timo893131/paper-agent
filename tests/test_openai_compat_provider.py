import httpx2
import openai
import pytest

from paperrag.config import Settings
from paperrag.llm import LLMError, LLMRefusal, Message, ToolCall, ToolSpec, get_llm
from paperrag.llm.openai_compat_provider import (
    OpenAICompatibleProvider,
    _ThinkFilter,
    strip_thinking,
)
from tests.conftest import Recorder

SEARCH = ToolSpec("search", "Search", {"type": "object", "properties": {"q": {"type": "string"}}})


def completion(message, finish="stop", usage=None):
    return {
        "id": "c1",
        "object": "chat.completion",
        "created": 0,
        "model": "openai/gpt-oss-120b",
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": usage
        or {
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "total_tokens": 120,
            "prompt_tokens_details": {"cached_tokens": 40},
        },
    }


def make(handler, **kw):
    client = openai.OpenAI(
        api_key="proxy-injected",
        base_url="http://groq.test/openai/v1",
        max_retries=kw.pop("max_retries", 0),
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
    )
    return OpenAICompatibleProvider("openai/gpt-oss-120b", client=client, **kw)


def test_tool_call_round_trip_uses_chat_completions_format():
    rec = Recorder()
    replies = [
        completion(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_9",
                        "type": "function",
                        "function": {"name": "search", "arguments": '{"q": "colbert"}'},
                    }
                ],
            },
            finish="tool_calls",
        ),
        completion({"role": "assistant", "content": "Found it."}),
    ]

    def handler(request):
        rec.requests.append(request)
        return httpx2.Response(200, json=replies[len(rec.requests) - 1])

    llm = make(handler, effort="low")
    first = llm.complete([Message("system", "Be brief."), Message("user", "find")], tools=[SEARCH])
    assert first.stop_reason == "tool_use"
    assert first.tool_calls == [ToolCall("call_9", "search", {"q": "colbert"})]
    assert (first.usage.input_tokens, first.usage.cache_read_tokens) == (60, 40)
    body = rec.body()
    assert rec.requests[0].url.path == "/openai/v1/chat/completions"
    assert body["messages"][0] == {"role": "system", "content": "Be brief."}
    assert body["reasoning_effort"] == "low"
    assert body["tools"][0]["function"]["name"] == "search"
    assert "temperature" not in body

    second = llm.complete(
        [
            Message("user", "find"),
            first.as_message(),
            Message("tool", "2 hits", tool_call_id="call_9", name="search"),
        ],
        tools=[SEARCH],
    )
    msgs = rec.body()["messages"]
    assert msgs[1]["tool_calls"][0]["function"] == {
        "name": "search",
        "arguments": '{"q": "colbert"}',
    }
    assert msgs[2] == {"role": "tool", "tool_call_id": "call_9", "content": "2 hits"}
    assert second.text == "Found it." and second.stop_reason == "end"


def test_think_tags_are_removed():
    assert strip_thinking("<think>hmm</think>\nAnswer [S1].") == "Answer [S1]."
    f = _ThinkFilter()
    out = "".join(f.feed(x) for x in ["<thi", "nk>secret", " stuff</th", "ink> Hel", "lo <", "b>"])
    assert out + f.flush() == "Hello <b>"


def test_stream_yields_text_and_groq_usage():
    chunks = [
        {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "Dense "}}]},
        {"choices": [{"index": 0, "delta": {"content": "wins."}}]},
        {
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "x_groq": {"usage": {"prompt_tokens": 50, "completion_tokens": 3}},
        },
    ]
    import json

    body = (
        "".join(
            "data: "
            + json.dumps(
                {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "m", **c}
            )
            + "\n\n"
            for c in chunks
        )
        + "data: [DONE]\n\n"
    )
    rec = Recorder()

    def handler(request):
        rec.requests.append(request)
        return httpx2.Response(
            200, content=body.encode(), headers={"content-type": "text/event-stream"}
        )

    events = list(make(handler).stream([Message("user", "q")]))
    assert "".join(e.text for e in events if e.type == "text") == "Dense wins."
    done = events[-1].response
    assert done.text == "Dense wins." and done.stop_reason == "end"
    assert (done.usage.input_tokens, done.usage.output_tokens) == (50, 3)
    assert rec.body()["stream_options"] == {"include_usage": True}


def test_429_is_retried_with_retry_after():
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx2.Response(
                429, json={"error": {"message": "rate"}}, headers={"retry-after": "0"}
            )
        return httpx2.Response(200, json=completion({"role": "assistant", "content": "ok"}))

    assert make(handler, max_retries=2).complete([Message("user", "q")]).text == "ok"
    assert len(calls) == 2


def test_exhausted_quota_becomes_llm_error_in_complete_and_stream():
    # e.g. Groq's daily token limit: retries cannot help, callers must get an LLMError.
    def handler(request):
        return httpx2.Response(429, json={"error": {"message": "tokens per day (TPD)"}})

    llm = make(handler)
    with pytest.raises(LLMError, match="TPD"):
        llm.complete([Message("user", "q")])
    with pytest.raises(LLMError, match="TPD"):
        list(llm.stream([Message("user", "q")]))


def test_content_filter_is_a_refusal():
    def handler(request):
        return httpx2.Response(
            200, json=completion({"role": "assistant", "content": ""}, "content_filter")
        )

    with pytest.raises(LLMRefusal):
        make(handler).complete([Message("user", "q")])


def test_factory_requires_base_url_and_model():
    with pytest.raises(ValueError, match="LLM_MODEL"):
        get_llm(Settings(llm_provider="openai_compatible"))
    with pytest.raises(ValueError, match="LLM_BASE_URL"):
        get_llm(Settings(llm_provider="openai_compatible", llm_model="m"))
    llm = get_llm(
        Settings(
            llm_provider="openai_compatible",
            llm_model="openai/gpt-oss-120b",
            llm_base_url="https://api.groq.com/openai/v1",
        )
    )
    assert llm.name == "openai_compatible" and llm.model == "openai/gpt-oss-120b"


def test_rate_limit_retries_are_counted_on_the_response():
    from paperrag.llm import http_stats

    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx2.Response(429, headers={"retry-after-ms": "10"}, json={"error": {}})
        return httpx2.Response(200, json=completion({"role": "assistant", "content": "ok"}))

    client = openai.OpenAI(
        api_key="proxy-injected",
        base_url="http://groq.test/openai/v1",
        max_retries=2,
        http_client=httpx2.Client(
            transport=httpx2.MockTransport(handler), event_hooks=http_stats.event_hooks()
        ),
    )
    p = OpenAICompatibleProvider("openai/gpt-oss-120b", client=client)
    r = p.complete([Message(role="user", content="hi")])
    assert r.text == "ok"
    assert r.http["attempts"] == 2 and r.http["rate_limited"] == 1
    assert r.http["retry_wait_ms"] > 0
    # outside a tracked call nothing is recorded, and a new call starts from zero
    assert p.complete([Message(role="user", content="hi")]).http["attempts"] == 1


def test_a_failed_call_carries_its_http_attempts():
    from paperrag.llm import http_stats

    def handler(request):
        return httpx2.Response(429, headers={"retry-after-ms": "5"}, json={"error": {}})

    client = openai.OpenAI(
        api_key="proxy-injected",
        base_url="http://groq.test/openai/v1",
        max_retries=2,
        http_client=httpx2.Client(
            transport=httpx2.MockTransport(handler), event_hooks=http_stats.event_hooks()
        ),
    )
    p = OpenAICompatibleProvider("openai/gpt-oss-120b", client=client)
    with pytest.raises(LLMError) as info:
        p.complete([Message(role="user", content="hi")])
    assert info.value.http["attempts"] == 3 and info.value.http["rate_limited"] == 3
    with pytest.raises(LLMError) as info:
        list(p.stream([Message(role="user", content="hi")]))
    assert info.value.http["attempts"] == 3


def test_error_messages_drop_the_account_org_id():
    # Groq names the organization in 429 messages, and errors are saved in traces.
    msg = "Rate limit reached for model `m` in organization `org_01abc9xyz` service tier"

    def handler(request):
        return httpx2.Response(429, json={"error": {"message": msg}})

    p = make(handler)
    for call in (p.complete, lambda m: list(p.stream(m))):
        with pytest.raises(LLMError) as info:
            call([Message(role="user", content="hi")])
        assert "org_01abc9xyz" not in str(info.value)
        assert "org_<redacted>" in str(info.value)
