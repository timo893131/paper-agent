"""Provider-neutral message, tool and response types.

Each provider converts these to its own wire format. The agent loop and the RAG
generator only ever see these types, so switching OPENAI <-> ANTHROPIC <-> OLLAMA
is a configuration change.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

Role = Literal["system", "user", "assistant", "tool"]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema of the arguments object


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Message:
    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    # For role == "tool": which call this result answers, and that tool's name.
    tool_call_id: str | None = None
    name: str | None = None
    is_error: bool = False
    # Provider-native assistant output (reasoning/thinking items, tool-use blocks).
    # Replayed unchanged to the same provider: reasoning models require it with tool calls.
    raw: Any = None
    raw_provider: str | None = None


@dataclass
class Usage:
    input_tokens: int = 0  # uncached input tokens
    output_tokens: int = 0
    cache_read_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cache_read_tokens + other.cache_read_tokens,
        )


StopReason = Literal["end", "tool_use", "max_tokens", "refusal", "other"]


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall]
    usage: Usage
    provider: str
    model: str
    stop_reason: StopReason
    raw: Any = None  # provider-native assistant output, see Message.raw
    # HTTP attempts behind this call (attempts, rate_limited, server_errors, retry_wait_ms),
    # see http_stats; None when the provider does not record them.
    http: dict[str, Any] | None = None

    def as_message(self) -> Message:
        return Message(
            role="assistant",
            content=self.text,
            tool_calls=list(self.tool_calls),
            raw=self.raw,
            raw_provider=self.provider,
        )


@dataclass
class StreamEvent:
    type: Literal["text", "done"]
    text: str = ""
    response: LLMResponse | None = None  # set on "done"


class LLMError(RuntimeError):
    """A provider call failed or returned something unusable."""

    # HTTP attempts behind the failed call, when the provider records them (see http_stats)
    http: dict[str, Any] | None = None


class LLMRefusal(LLMError):
    """The model declined the request (e.g. a safety classifier)."""


class LLMProvider(Protocol):
    name: str
    model: str

    def complete(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse: ...

    def stream(
        self, messages: list[Message], max_tokens: int | None = None
    ) -> Iterator[StreamEvent]:
        """Stream a text answer (no tools). The last event is "done" with the full response."""
        ...


def split_system(messages: list[Message]) -> tuple[str, list[Message]]:
    """Pull system messages out (both OpenAI Responses and Anthropic take them separately)."""
    system = "\n\n".join(m.content for m in messages if m.role == "system")
    return system, [m for m in messages if m.role != "system"]
