"""OpenAI via the Responses API.

Why Responses and not Chat Completions: OpenAI's model page for gpt-6-luna says Chat
Completions supports function calling only with reasoning effort "none"; the Responses
API supports tools at every effort. Requests run stateless (store=False), so reasoning
items come back with encrypted content and are replayed unchanged with tool results.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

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
    split_system,
)


class OpenAIProvider:
    name = "openai"

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        effort: str | None = None,
        max_tokens: int = 16000,
        client: OpenAI | None = None,
    ):
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.client = client or OpenAI(
            api_key=api_key,
            http_client=DefaultHttpxClient(event_hooks=http_stats.event_hooks()),
        )

    # ---- request building -------------------------------------------------
    def _input(self, messages: list[Message]) -> tuple[str, list[Any]]:
        system, rest = split_system(messages)
        items: list[Any] = []
        for m in rest:
            if m.role == "user":
                items.append({"role": "user", "content": m.content})
            elif m.role == "assistant":
                if m.raw is not None and m.raw_provider == self.name:
                    items.extend(m.raw)  # reasoning + function_call items, unchanged
                    continue
                if m.content:
                    items.append({"role": "assistant", "content": m.content})
                for call in m.tool_calls:
                    items.append(
                        {
                            "type": "function_call",
                            "call_id": call.id,
                            "name": call.name,
                            "arguments": json.dumps(call.arguments),
                        }
                    )
            elif m.role == "tool":
                items.append(
                    {"type": "function_call_output", "call_id": m.tool_call_id, "output": m.content}
                )
        return system, items

    def _request(self, messages, tools, max_tokens) -> dict[str, Any]:
        instructions, items = self._input(messages)
        params: dict[str, Any] = {
            "model": self.model,
            "input": items,
            "max_output_tokens": max_tokens or self.max_tokens,
            "store": False,
        }
        if instructions:
            params["instructions"] = instructions
        if self.effort:
            params["reasoning"] = {"effort": self.effort}
        if tools:
            params["tools"] = [
                {
                    "type": "function",
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                    "strict": False,
                }
                for t in tools
            ]
        return params

    # ---- response parsing -------------------------------------------------
    def _parse(self, response: Any) -> LLMResponse:
        if response.status == "failed":
            raise LLMError(f"OpenAI response failed: {response.error}")
        text_parts: list[str] = []
        calls: list[ToolCall] = []
        for item in response.output:
            if item.type == "message":
                for part in item.content:
                    if part.type == "refusal":
                        raise LLMRefusal(part.refusal)
                    if part.type == "output_text":
                        text_parts.append(part.text)
            elif item.type == "function_call":
                try:
                    args = json.loads(item.arguments or "{}")
                except json.JSONDecodeError as exc:
                    raise LLMError(f"tool {item.name} returned invalid JSON arguments") from exc
                calls.append(ToolCall(id=item.call_id, name=item.name, arguments=args))

        usage = Usage()
        if response.usage is not None:
            details = getattr(response.usage, "input_tokens_details", None)
            cached = getattr(details, "cached_tokens", 0) or 0
            usage = Usage(
                input_tokens=response.usage.input_tokens - cached,
                output_tokens=response.usage.output_tokens,
                cache_read_tokens=cached,
            )

        if calls:
            stop = "tool_use"
        elif response.status == "incomplete":
            reason = getattr(response.incomplete_details, "reason", None)
            stop = "max_tokens" if reason == "max_output_tokens" else "other"
        else:
            stop = "end"
        return LLMResponse(
            text="".join(text_parts),
            tool_calls=calls,
            usage=usage,
            provider=self.name,
            model=self.model,
            stop_reason=stop,
            raw=list(response.output),
        )

    # ---- public API -------------------------------------------------------
    def complete(self, messages, tools: list[ToolSpec] | None = None, max_tokens=None):
        with http_stats.track() as stats:
            raw = self.client.responses.create(**self._request(messages, tools, max_tokens))
        response = self._parse(raw)
        response.http = stats.to_dict()
        return response

    def stream(self, messages, max_tokens=None) -> Iterator[StreamEvent]:
        params = self._request(messages, None, max_tokens)
        final = None
        with http_stats.track() as stats:  # retries happen before the first event
            events = self.client.responses.create(**params, stream=True)
        for event in events:
            if event.type == "response.output_text.delta":
                yield StreamEvent(type="text", text=event.delta)
            elif event.type in ("response.completed", "response.incomplete"):
                final = event.response
            elif event.type == "response.failed":
                raise LLMError(f"OpenAI response failed: {event.response.error}")
            elif event.type == "error":
                raise LLMError(f"OpenAI stream error: {event.message}")
        if final is None:
            raise LLMError("OpenAI stream ended without a final response")
        response = self._parse(final)
        response.http = stats.to_dict()
        yield StreamEvent(type="done", response=response)
