"""Local models via Ollama's /api/chat (tool calling supported by tool-capable models)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import ollama

from .base import LLMError, LLMResponse, Message, StreamEvent, ToolCall, ToolSpec, Usage


class OllamaProvider:
    name = "ollama"

    def __init__(
        self,
        model: str,
        host: str = "http://localhost:11434",
        max_tokens: int = 16000,
        client: ollama.Client | None = None,
    ):
        self.model = model
        self.max_tokens = max_tokens
        self.client = client or ollama.Client(host=host)

    def _messages(self, messages: list[Message]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in messages:
            if m.role == "tool":
                out.append({"role": "tool", "content": m.content, "tool_name": m.name})
            elif m.role == "assistant" and m.tool_calls:
                out.append(
                    {
                        "role": "assistant",
                        "content": m.content,
                        "tool_calls": [
                            {"function": {"name": c.name, "arguments": c.arguments}}
                            for c in m.tool_calls
                        ],
                    }
                )
            else:
                out.append({"role": m.role, "content": m.content})
        return out

    def _request(self, messages, tools, max_tokens) -> dict[str, Any]:
        params: dict[str, Any] = {
            "model": self.model,
            "messages": self._messages(messages),
            "options": {"num_predict": max_tokens or self.max_tokens},
        }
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

    def _parse(self, resp: Any, text: str | None = None) -> LLMResponse:
        msg = resp.message
        # Ollama tool calls carry no ids; number them so results can be matched.
        calls = [
            ToolCall(
                id=f"call_{i}", name=c.function.name, arguments=dict(c.function.arguments or {})
            )
            for i, c in enumerate(msg.tool_calls or [])
        ]
        usage = Usage(input_tokens=resp.prompt_eval_count or 0, output_tokens=resp.eval_count or 0)
        if calls:
            stop = "tool_use"
        elif resp.done_reason == "length":
            stop = "max_tokens"
        else:
            stop = "end"
        return LLMResponse(
            text=text if text is not None else (msg.content or ""),
            tool_calls=calls,
            usage=usage,
            provider=self.name,
            model=self.model,
            stop_reason=stop,
        )

    def complete(self, messages, tools: list[ToolSpec] | None = None, max_tokens=None):
        try:
            return self._parse(self.client.chat(**self._request(messages, tools, max_tokens)))
        except ollama.ResponseError as exc:
            raise LLMError(f"Ollama error: {exc.error}") from exc

    def stream(self, messages, max_tokens=None) -> Iterator[StreamEvent]:
        parts: list[str] = []
        last = None
        try:
            for chunk in self.client.chat(**self._request(messages, None, max_tokens), stream=True):
                if chunk.message.content:
                    parts.append(chunk.message.content)
                    yield StreamEvent(type="text", text=chunk.message.content)
                last = chunk
        except ollama.ResponseError as exc:
            raise LLMError(f"Ollama error: {exc.error}") from exc
        if last is None:
            raise LLMError("Ollama stream ended without output")
        yield StreamEvent(type="done", response=self._parse(last, text="".join(parts)))
