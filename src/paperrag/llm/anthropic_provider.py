"""Anthropic Claude via the Messages API (beta namespace, for server-side refusal fallback).

Notes for current models (Claude Opus 5.5 default):
- Thinking is always on (adaptive); depth is set with output_config.effort, not budgets.
- No temperature/top_p, no forced tool_choice: requests leave them out.
- The assistant turn's content blocks (thinking, tool_use) are replayed unchanged.
- `fallbacks="default"` lets the API retry a policy-declined request on the model's
  server-defined fallback; on models without fallback support it is a no-op.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack
from typing import Any

import anthropic

from . import http_stats
from .base import (
    LLMRefusal,
    LLMResponse,
    Message,
    StreamEvent,
    ToolCall,
    ToolSpec,
    Usage,
    split_system,
)

FALLBACK_BETA = "server-side-fallback-2026-07-01"
# Blocks dropped before the last `fallback` boundary when echoing a mid-output fallback turn.
_PRE_BOUNDARY_DROP = {"thinking", "redacted_thinking", "tool_use"}


def _echo_content(blocks: list[Any]) -> list[Any]:
    """Assistant content to send back. Without a fallback boundary: unchanged."""
    boundary = max((i for i, b in enumerate(blocks) if b.type == "fallback"), default=-1)
    if boundary < 0:
        return list(blocks)
    return [b for i, b in enumerate(blocks) if i >= boundary or b.type not in _PRE_BOUNDARY_DROP]


class AnthropicProvider:
    name = "anthropic"

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        effort: str | None = None,
        max_tokens: int = 16000,
        fallbacks: bool = True,
        client: anthropic.Anthropic | None = None,
    ):
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.fallbacks = fallbacks
        # With no api_key the SDK resolves ANTHROPIC_API_KEY or an `ant auth login` profile.
        http = anthropic.DefaultHttpxClient(event_hooks=http_stats.event_hooks())
        self.client = client or (
            anthropic.Anthropic(api_key=api_key, http_client=http)
            if api_key
            else anthropic.Anthropic(http_client=http)
        )

    # ---- request building -------------------------------------------------
    def _messages(self, messages: list[Message]) -> tuple[str, list[dict[str, Any]]]:
        system, rest = split_system(messages)
        out: list[dict[str, Any]] = []
        for m in rest:
            if m.role == "user":
                prev = out[-1] if out else None
                if prev and prev["role"] == "user" and isinstance(prev["content"], list):
                    # text after tool results (e.g. the agent's budget notice) joins that turn
                    prev["content"].append({"type": "text", "text": m.content})
                else:
                    out.append({"role": "user", "content": m.content})
            elif m.role == "assistant":
                if m.raw is not None and m.raw_provider == self.name:
                    out.append({"role": "assistant", "content": _echo_content(m.raw)})
                    continue
                blocks: list[dict[str, Any]] = []
                if m.content:
                    blocks.append({"type": "text", "text": m.content})
                blocks += [
                    {"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments}
                    for c in m.tool_calls
                ]
                out.append({"role": "assistant", "content": blocks})
            elif m.role == "tool":
                result = {
                    "type": "tool_result",
                    "tool_use_id": m.tool_call_id,
                    "content": m.content,
                    "is_error": m.is_error,
                }
                # All results of one turn go back in a single user message.
                prev = out[-1] if out else None
                if prev and prev["role"] == "user" and isinstance(prev["content"], list):
                    prev["content"].append(result)
                else:
                    out.append({"role": "user", "content": [result]})
        return system, out

    def _request(self, messages, tools, max_tokens) -> dict[str, Any]:
        system, msgs = self._messages(messages)
        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens or self.max_tokens,
            "messages": msgs,
        }
        if system:
            params["system"] = system
        if self.effort:
            params["output_config"] = {"effort": self.effort}
        if tools:
            params["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.parameters}
                for t in tools
            ]
        if self.fallbacks:
            params["betas"] = [FALLBACK_BETA]
            params["fallbacks"] = "default"
        return params

    # ---- response parsing -------------------------------------------------
    def _parse(self, message: Any) -> LLMResponse:
        if message.stop_reason == "refusal":
            details = getattr(message, "stop_details", None)
            category = getattr(details, "category", None)
            raise LLMRefusal(f"Claude declined the request (category: {category})")
        blocks = list(message.content)
        boundary = max((i for i, b in enumerate(blocks) if b.type == "fallback"), default=-1)
        live = blocks[boundary + 1 :]
        text = "".join(b.text for b in live if b.type == "text")
        calls = [
            ToolCall(id=b.id, name=b.name, arguments=dict(b.input))
            for b in live
            if b.type == "tool_use"
        ]
        u = message.usage
        usage = Usage(
            input_tokens=u.input_tokens or 0,
            output_tokens=u.output_tokens or 0,
            cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
        )
        stop = {"end_turn": "end", "tool_use": "tool_use", "max_tokens": "max_tokens"}.get(
            message.stop_reason, "other"
        )
        return LLMResponse(
            text=text,
            tool_calls=calls,
            usage=usage,
            provider=self.name,
            model=message.model,  # the model that served it (differs after a fallback)
            stop_reason=stop,
            raw=blocks,
        )

    # ---- public API -------------------------------------------------------
    def complete(self, messages, tools: list[ToolSpec] | None = None, max_tokens=None):
        with http_stats.track() as stats:
            raw = self.client.beta.messages.create(**self._request(messages, tools, max_tokens))
        response = self._parse(raw)
        response.http = stats.to_dict()
        return response

    def stream(self, messages, max_tokens=None) -> Iterator[StreamEvent]:
        with ExitStack() as stack:
            with http_stats.track() as stats:  # the request (and its retries) is sent here
                stream = stack.enter_context(
                    self.client.beta.messages.stream(**self._request(messages, None, max_tokens))
                )
            for event in stream:
                if event.type == "text":
                    yield StreamEvent(type="text", text=event.text)
            final = stream.get_final_message()
        response = self._parse(final)
        response.http = stats.to_dict()
        yield StreamEvent(type="done", response=response)
