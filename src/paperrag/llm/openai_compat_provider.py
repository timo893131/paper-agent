"""Any OpenAI-compatible Chat Completions endpoint: Groq, Gemini's OpenAI endpoint, OpenRouter,
vLLM, LM Studio... Selected with LLM_PROVIDER=openai_compatible and LLM_BASE_URL.

Why a separate provider: OpenAIProvider uses the Responses API (needed for gpt-6-luna tool
calling), which most compatible servers do not implement; Chat Completions is the common
denominator. Free tiers rate-limit hard, so the client retries 429s, honouring Retry-After.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from typing import Any

import openai
from openai import DefaultHttpxClient, OpenAI

from . import http_stats
from .base import (
    LLMError,
    LLMRefusal,
    LLMResponse,
    Message,
    StreamEvent,
    ToolCall,
    ToolSpec,
    Usage,
)

_THINK_RE = re.compile(r"<think>.*?(?:</think>|$)\s*", re.S)


def strip_thinking(text: str) -> str:
    """Some open models (Qwen, DeepSeek) put their reasoning in <think> tags in the content."""
    return _THINK_RE.sub("", text)


class _ThinkFilter:
    """Streaming version of strip_thinking: hides text between <think> and </think>."""

    def __init__(self):
        self.buf = ""
        self.inside = False

    def feed(self, text: str) -> str:
        self.buf += text
        out = []
        while self.buf:
            if self.inside:
                end = self.buf.find("</think>")
                if end < 0:
                    self.buf = self.buf[-8:]  # keep a possible partial closing tag
                    return "".join(out)
                self.buf = self.buf[end + 8 :].lstrip()
                self.inside = False
            else:
                start = self.buf.find("<think>")
                if start < 0:
                    # Hold back a possible partial "<think>" at the end.
                    n = len(self.buf)
                    keep = next(
                        (k for k in range(min(6, n), 0, -1) if "<think>".startswith(self.buf[-k:])),
                        0,
                    )
                    out.append(self.buf[: len(self.buf) - keep])
                    self.buf = self.buf[len(self.buf) - keep :]
                    return "".join(out)
                out.append(self.buf[:start])
                self.buf = self.buf[start + 7 :]
                self.inside = True
        return "".join(out)

    def flush(self) -> str:
        rest, self.buf = ("" if self.inside else self.buf), ""
        return rest


_ORG_ID = re.compile(r"\borg_[A-Za-z0-9]+")


def _redact(exc: Exception) -> str:
    """Error text without account ids: Groq puts the organization id in 429
    messages, and these messages end up in saved traces."""
    return _ORG_ID.sub("org_<redacted>", str(exc))


class OpenAICompatibleProvider:
    name = "openai_compatible"

    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        effort: str | None = None,
        max_tokens: int = 16000,
        max_retries: int = 8,
        client: OpenAI | None = None,
    ):
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        # A placeholder key is fine when a proxy injects the real one.
        self.client = client or OpenAI(
            base_url=base_url,
            api_key=api_key or "unset",
            max_retries=max_retries,
            http_client=DefaultHttpxClient(event_hooks=http_stats.event_hooks()),
        )

    def _messages(self, messages: list[Message]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in messages:
            if m.role in ("system", "user"):
                out.append({"role": m.role, "content": m.content})
            elif m.role == "assistant":
                msg: dict[str, Any] = {"role": "assistant", "content": m.content or None}
                if m.tool_calls:
                    msg["tool_calls"] = [
                        {
                            "id": c.id,
                            "type": "function",
                            "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                        }
                        for c in m.tool_calls
                    ]
                out.append(msg)
            elif m.role == "tool":
                out.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content})
        return out

    def _request(self, messages, tools, max_tokens) -> dict[str, Any]:
        params: dict[str, Any] = {
            "model": self.model,
            "messages": self._messages(messages),
            # `max_tokens`, not `max_completion_tokens`: every compatible server accepts it.
            "max_tokens": max_tokens or self.max_tokens,
        }
        if self.effort:
            params["reasoning_effort"] = self.effort
        if tools:
            params["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters,
                    },
                }
                for t in tools
            ]
        return params

    @staticmethod
    def _usage(u: Any) -> Usage:
        if u is None:
            return Usage()
        if isinstance(u, dict):
            prompt, completion = u.get("prompt_tokens", 0), u.get("completion_tokens", 0)
            cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
        else:
            prompt, completion = u.prompt_tokens or 0, u.completion_tokens or 0
            details = getattr(u, "prompt_tokens_details", None)
            cached = getattr(details, "cached_tokens", 0) or 0
        return Usage(
            input_tokens=prompt - cached, output_tokens=completion, cache_read_tokens=cached
        )

    def _parse(self, completion: Any) -> LLMResponse:
        if not completion.choices:
            raise LLMError("empty response (no choices)")
        choice = completion.choices[0]
        if choice.finish_reason == "content_filter":
            raise LLMRefusal("the provider's content filter blocked the response")
        msg = choice.message
        calls = []
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError as exc:
                raise LLMError(f"tool {tc.function.name} returned invalid JSON arguments") from exc
            calls.append(ToolCall(id=tc.id, name=tc.function.name, arguments=args))
        stop = {"stop": "end", "tool_calls": "tool_use", "length": "max_tokens"}.get(
            choice.finish_reason, "other"
        )
        if calls:
            stop = "tool_use"
        return LLMResponse(
            text=strip_thinking(msg.content or ""),
            tool_calls=calls,
            usage=self._usage(completion.usage),
            provider=self.name,
            model=completion.model or self.model,
            stop_reason=stop,
        )

    def _failed(self, exc: Exception, stats: http_stats.CallStats) -> LLMError:
        err = LLMError(f"{self.name} request failed: {_redact(exc)}")
        err.http = stats.to_dict()
        return err

    def complete(self, messages, tools: list[ToolSpec] | None = None, max_tokens=None):
        with http_stats.track() as stats:
            try:
                completion = self.client.chat.completions.create(
                    **self._request(messages, tools, max_tokens)
                )
            except openai.APIError as exc:  # after the SDK's own retries
                raise self._failed(exc, stats) from exc
        response = self._parse(completion)
        response.http = stats.to_dict()
        return response

    def stream(self, messages, max_tokens=None) -> Iterator[StreamEvent]:
        try:
            yield from self._stream(messages, max_tokens)
        except openai.APIError as exc:
            raise LLMError(f"{self.name} request failed: {_redact(exc)}") from exc

    def _stream(self, messages, max_tokens=None) -> Iterator[StreamEvent]:
        params = self._request(messages, None, max_tokens)
        params |= {"stream": True, "stream_options": {"include_usage": True}}
        think = _ThinkFilter()
        parts: list[str] = []
        usage, finish, model = None, None, self.model
        with http_stats.track() as stats:  # retries happen before the first chunk
            try:
                chunks = self.client.chat.completions.create(**params)
            except openai.APIError as exc:
                raise self._failed(exc, stats) from exc
        for chunk in chunks:
            model = chunk.model or model
            if chunk.usage is not None:
                usage = chunk.usage
            extra = (chunk.model_extra or {}).get("x_groq") or {}
            if usage is None and extra.get("usage"):
                usage = extra["usage"]  # Groq reports usage here in the last chunk
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            finish = choice.finish_reason or finish
            text = think.feed(choice.delta.content or "") if choice.delta else ""
            if text:
                parts.append(text)
                yield StreamEvent(type="text", text=text)
        tail = think.flush()
        if tail:
            parts.append(tail)
            yield StreamEvent(type="text", text=tail)
        if finish == "content_filter":
            raise LLMRefusal("the provider's content filter blocked the response")
        stop = {"stop": "end", "length": "max_tokens"}.get(finish, "other")
        yield StreamEvent(
            type="done",
            response=LLMResponse(
                text="".join(parts),
                tool_calls=[],
                usage=self._usage(usage),
                provider=self.name,
                model=model,
                stop_reason=stop,
                http=stats.to_dict(),
            ),
        )
