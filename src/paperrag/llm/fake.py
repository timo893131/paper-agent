"""Deterministic provider for tests, CI and running the stack without any API key."""

from __future__ import annotations

from collections.abc import Callable, Iterator

from .base import LLMResponse, Message, StreamEvent, ToolSpec, Usage

Responder = Callable[[list[Message], list[ToolSpec] | None], LLMResponse]


def _approx_tokens(text: str) -> int:
    return max(1, len(text.split()))


class FakeProvider:
    """Replays scripted responses in order; with no script, echoes the last user message."""

    name = "fake"

    def __init__(
        self, model: str = "fake-echo", script: list[LLMResponse | Responder] | None = None
    ):
        self.model = model
        self.script = list(script or [])
        self.calls: list[tuple[list[Message], list[ToolSpec] | None]] = []

    def complete(self, messages, tools=None, max_tokens=None) -> LLMResponse:
        self.calls.append((list(messages), tools))
        if self.script:
            step = self.script.pop(0)
            return step(messages, tools) if callable(step) else step
        last_user = next((m.content for m in reversed(messages) if m.role == "user"), "")
        text = f"[fake model] You asked: {last_user}"
        return LLMResponse(
            text=text,
            tool_calls=[],
            usage=Usage(
                input_tokens=sum(_approx_tokens(m.content) for m in messages),
                output_tokens=_approx_tokens(text),
            ),
            provider=self.name,
            model=self.model,
            stop_reason="end",
        )

    def stream(self, messages, max_tokens=None) -> Iterator[StreamEvent]:
        response = self.complete(messages, None, max_tokens)
        words = response.text.split(" ")
        for i, word in enumerate(words):
            yield StreamEvent(type="text", text=word if i == 0 else " " + word)
        yield StreamEvent(type="done", response=response)
