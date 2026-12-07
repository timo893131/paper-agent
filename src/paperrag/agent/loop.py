"""The agent loop: the model calls tools until it writes a final answer, within step, tool
and token budgets. Provider-neutral: it only uses the LLMProvider interface."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

from ..llm import LLMError, LLMProvider, LLMRefusal, Message, cost_usd
from ..rag.answer import (
    REFUSAL_TEXT,
    SENTINEL,
    Answer,
    check_citations,
    citation_payload,
)
from .tools import Toolbox, ToolError
from .trace import Step, Trace

SYSTEM_PROMPT = f"""You are a research assistant that answers questions about research \
papers. You work in steps: call tools to find evidence, then write the answer.

How to work:
- Start from the local index. When the question names papers or methods, call list_papers \
first to find their arXiv ids.
- When a question compares papers or asks about several of them, search each paper \
separately (search_papers with arxiv_ids) so that every part of the question has its own \
evidence.
- If a search does not find what you need, search again with other wording (the paper's own \
terms) before concluding that the information is missing.
{{arxiv_rule}}
- Stop searching once the passages answer every part of the question.

The answer:
- Use only the passages returned by search_papers, not background knowledge.
- Support every factual sentence with the labels of the passages it relies on, written as \
[S1] or [S2][S5] at the end of the sentence. Cite only labels you have seen.
- When the passages come from different papers, say which paper each claim comes from.
- If the passages answer only part of the question, answer that part and say what is missing.
- If the passages contain none of the information needed, reply with exactly {SENTINEL} and \
nothing else.
- Be concise: a short paragraph, or a short list when the question asks for one."""

# Name only the tools a run offers: a model told about a tool it was not given tries to call
# it anyway (seen in a real run with ingesting off; the provider rejects the call).
ARXIV_RULE = {
    True: "- Use search_arxiv and ingest_paper only when the question needs a paper that is "
    "not indexed.",
    False: "- Papers cannot be added in this run. Use search_arxiv only to check whether a "
    "paper the question needs exists; if it is not indexed, say so in the answer.",
}


def system_prompt(allow_ingest: bool) -> str:
    return SYSTEM_PROMPT.replace("{arxiv_rule}", ARXIV_RULE[allow_ingest])


BUDGET_PROMPT = (
    "The step budget is used up. Do not call tools. Write the final answer now from the "
    f"passages you have, or reply {SENTINEL}."
)


@dataclass
class AgentConfig:
    max_steps: int = 8  # model calls, including the final answer
    max_tool_calls: int = 16
    max_total_tokens: int = 60_000  # input + output over the run
    max_tokens: int | None = None  # per model call; None = the provider's default
    allow_ingest: bool = True
    max_ingest: int = 3
    search_k: int = 6
    # A failed model call is retried this many times before the run ends. The provider SDK
    # already retries 429/5xx; this covers generations the service could not parse (Groq
    # answers 400 when gpt-oss writes a malformed tool call), which a new sample usually fixes.
    llm_retries: int = 1


def _usage(u) -> dict[str, int]:
    return {
        "input_tokens": u.input_tokens,
        "output_tokens": u.output_tokens,
        "cache_read_tokens": u.cache_read_tokens,
    }


def _preview(result: dict[str, Any]) -> dict[str, Any]:
    """What the trace keeps of a tool result: passages without their full text."""
    if "passages" in result:
        return result | {
            "passages": [
                {k: v for k, v in p.items() if k != "text"} | {"chars": len(p["text"])}
                for p in result["passages"]
            ]
        }
    return result


class Agent:
    def __init__(self, llm: LLMProvider, toolbox: Toolbox, config: AgentConfig | None = None):
        self.llm = llm
        self.tools = toolbox
        self.config = config or AgentConfig()

    def run(self, question: str, run_id: str | None = None) -> Iterator[tuple[str, Any]]:
        """Events: ("start", trace header), ("step", Step) for every model and tool call,
        then ("done", Trace)."""
        cfg = self.config
        started = time.perf_counter()
        trace = Trace(
            run_id=run_id or uuid.uuid4().hex[:12],
            question=question,
            started_at=datetime.now(UTC).isoformat(timespec="seconds"),
            provider=self.llm.name,
            model=self.llm.model,
            config=asdict(cfg) | {"scope": self.tools.scope},
        )
        yield "start", {k: v for k, v in asdict(trace).items() if k != "steps"}
        specs = self.tools.specs()
        messages = [
            Message(role="system", content=system_prompt(cfg.allow_ingest)),
            Message(role="user", content=question),
        ]
        tool_calls = tokens = 0
        final_text: str | None = None

        def finish(status: str, **kw: Any) -> tuple[str, Trace]:
            trace.status = status
            for k, v in kw.items():
                setattr(trace, k, v)
            trace.latency_ms = round((time.perf_counter() - started) * 1000, 1)
            return "done", trace

        for i in range(cfg.max_steps):
            last = i == cfg.max_steps - 1 or tokens >= cfg.max_total_tokens
            if last and i > 0:
                trace.budget_exhausted = True
                messages.append(Message(role="user", content=BUDGET_PROMPT))
            resp = None
            for attempt in range(cfg.llm_retries + 1):
                t = time.perf_counter()
                try:
                    resp = self.llm.complete(
                        messages, tools=None if last else specs, max_tokens=cfg.max_tokens
                    )
                    break
                except LLMError as exc:
                    trace.steps.append(
                        Step(
                            len(trace.steps) + 1,
                            "llm",
                            self.llm.model,
                            round((time.perf_counter() - t) * 1000, 1),
                            {"messages": len(messages), "attempt": attempt + 1},
                            {},
                            error=str(exc)[:500],
                            http=exc.http,
                        )
                    )
                    yield "step", trace.steps[-1]
                    if isinstance(exc, LLMRefusal) or attempt == cfg.llm_retries:
                        yield finish("error", error=str(exc)[:500])
                        return
            assert resp is not None
            tokens += resp.usage.input_tokens + resp.usage.output_tokens
            tokens += resp.usage.cache_read_tokens
            step = Step(
                len(trace.steps) + 1,
                "llm",
                resp.model,
                round((time.perf_counter() - t) * 1000, 1),
                {"messages": len(messages), "tools_offered": not last},
                {
                    "text": resp.text,
                    "tool_calls": [
                        {"name": c.name, "arguments": c.arguments} for c in resp.tool_calls
                    ],
                    "stop_reason": resp.stop_reason,
                },
                usage=_usage(resp.usage),
                cost_usd=cost_usd(resp.provider, resp.model, resp.usage),
                http=resp.http,
            )
            trace.steps.append(step)
            yield "step", step
            messages.append(resp.as_message())
            if not resp.tool_calls:
                final_text = resp.text
                break
            for call in resp.tool_calls:
                t = time.perf_counter()
                error = None
                if tool_calls >= cfg.max_tool_calls:
                    result: dict[str, Any] = {"error": "tool call budget exhausted"}
                    error = result["error"]
                else:
                    tool_calls += 1
                    try:
                        result = self.tools.call(call.name, call.arguments)
                    except ToolError as exc:
                        result, error = {"error": str(exc)}, str(exc)
                    except Exception as exc:  # a failing service must not kill the run
                        error = f"{type(exc).__name__}: {exc}"[:500]
                        result = {"error": error}
                tstep = Step(
                    len(trace.steps) + 1,
                    "tool",
                    call.name,
                    round((time.perf_counter() - t) * 1000, 1),
                    call.arguments,
                    _preview(result),
                    error=error,
                )
                trace.steps.append(tstep)
                yield "step", tstep
                messages.append(
                    Message(
                        role="tool",
                        content=json.dumps(result, ensure_ascii=False),
                        tool_call_id=call.id,
                        name=call.name,
                        is_error=error is not None,
                    )
                )

        if final_text is None:  # the last call was offered no tools, so this is unreachable
            yield finish("error", error="no final answer")
            return
        if final_text.strip().startswith(SENTINEL) or not final_text.strip():
            reason = "model_insufficient_evidence" if final_text.strip() else "empty_answer"
            yield finish("refused", answer=REFUSAL_TEXT, refusal_reason=reason)
            return
        sources = self.tools.registry.hits
        check = check_citations(final_text, len(sources))
        yield finish(
            "answered",
            answer=check.answer,
            citations=[citation_payload(n, sources[n - 1]) for n in check.cited],
            invalid_citations=check.invalid,
        )


class AgentAnswerEngine:
    """Adapter with AnswerEngine's `answer()` so the stage 3 answer evaluation (rule grades,
    LLM judge, resume) scores agent runs exactly like plain RAG answers."""

    def __init__(self, make_agent, store=None):
        self.make_agent = make_agent  # () -> Agent, a fresh toolbox per question
        self.store = store

    def answer(self, question: str, **_: Any) -> Answer:
        trace = None
        for name, data in self.make_agent().run(question):
            if name == "done":
                trace = data
        assert trace is not None
        if self.store is not None:
            self.store.save(trace)
        totals = trace.totals()
        meta: dict[str, Any] = {
            "latency_ms": trace.latency_ms,
            "llm_ms": totals["llm_ms"],
            "first_token_ms": None,
            "model": trace.model,
            "usage": {
                "input_tokens": totals["input_tokens"] + totals["cache_read_tokens"],
                "output_tokens": totals["output_tokens"],
            },
            "cost_usd": totals["cost_usd"],
            "run_id": trace.run_id,
            "steps": totals["llm_calls"],
            "tool_calls": totals["tool_calls"],
            "budget_exhausted": trace.budget_exhausted,
        }
        if trace.status == "error":
            meta["error"] = trace.error
        return Answer(
            question=question,
            answer=trace.answer,
            refused=trace.status == "refused",
            refusal_reason=trace.refusal_reason,
            citations=trace.citations,
            invalid_citations=trace.invalid_citations,
            retrieval=None,
            meta=meta,
        )
