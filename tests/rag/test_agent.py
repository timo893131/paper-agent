"""The agent loop, tools, traces and API, with a scripted fake model (deterministic, offline)."""

import json

import pytest
from fastapi.testclient import TestClient

from paperrag.agent import AgentConfig, FileTraceStore, build_agent
from paperrag.agent.loop import BUDGET_PROMPT, Agent, AgentAnswerEngine
from paperrag.agent.tools import Toolbox
from paperrag.api.main import app, llm_dependency, rag_dependency
from paperrag.config import get_settings
from paperrag.llm import LLMError, LLMResponse, ToolCall, Usage
from paperrag.llm.fake import FakeProvider
from paperrag.rag.arxiv import PaperMeta

from ..test_api import parse_sse
from .helpers import index_two_papers, memory_rag


def reply(text="", calls=(), stop="end"):
    return LLMResponse(
        text=text,
        tool_calls=[ToolCall(f"c{i}", n, a) for i, (n, a) in enumerate(calls)],
        usage=Usage(100, 20),
        provider="fake",
        model="fake-echo",
        stop_reason="tool_use" if calls else stop,
    )


def tool_results(messages):
    return [json.loads(m.content) for m in messages if m.role == "tool"]


@pytest.fixture
def rag(tmp_path):
    r = memory_rag(tmp_path)
    index_two_papers(r, tmp_path)
    return r


def agent(rag, script, **cfg):
    config = AgentConfig(**cfg)
    tools = Toolbox(rag, allow_ingest=config.allow_ingest, max_ingest=config.max_ingest)
    return Agent(FakeProvider(script=script), tools, config)


def run(a, q="question"):
    events = list(a.run(q))
    assert events[0][0] == "start" and events[-1][0] == "done"
    return events, events[-1][1]


def test_compares_two_papers_with_one_search_each_and_cites_both(rag):
    def final(messages, tools):
        found = tool_results(messages)
        a = next(p for p in found[1]["passages"] if "128" in p["text"])
        b = next(p for p in found[2]["passages"] if "92 percent" in p["text"])
        return reply(
            f"Paper A used batch size 128 [{a['label']}]. Paper B reached 92% [{b['label']}]."
        )

    script = [
        reply(calls=[("list_papers", {})]),
        reply(
            calls=[
                ("search_papers", {"query": "batch size", "arxiv_ids": ["1111.00001"]}),
                ("search_papers", {"query": "folding accuracy", "arxiv_ids": ["2222.00002"]}),
            ]
        ),
        final,
    ]
    events, trace = run(agent(rag, script))
    assert trace.status == "answered"
    assert {c["arxiv_id"] for c in trace.citations} == {"1111.00001", "2222.00002"}
    assert [(s.kind, s.name) for s in trace.steps] == [
        ("llm", "fake-echo"),
        ("tool", "list_papers"),
        ("llm", "fake-echo"),
        ("tool", "search_papers"),
        ("tool", "search_papers"),
        ("llm", "fake-echo"),
    ]
    # scoped searches only return that paper; the trace keeps passages without their text
    assert {p["arxiv_id"] for p in trace.steps[3].output["passages"]} == {"1111.00001"}
    assert "text" not in trace.steps[3].output["passages"][0]
    assert sum(1 for e in events if e[0] == "step") == 6
    t = trace.totals()
    assert (t["llm_calls"], t["tool_calls"], t["input_tokens"], t["output_tokens"]) == (
        3,
        3,
        300,
        60,
    )


def test_labels_are_stable_across_searches_and_unknown_labels_are_removed(rag):
    def final(messages, tools):
        first, second = tool_results(messages)
        assert first["passages"][0]["label"] == second["passages"][0]["label"]  # same chunk
        return reply(f"Batch size 128 [{first['passages'][0]['label']}][S99].")

    script = [
        reply(calls=[("search_papers", {"query": "batch size 128"})]),
        reply(calls=[("search_papers", {"query": "batch size 128"})]),
        final,
    ]
    _, trace = run(agent(rag, script))
    assert trace.invalid_citations == ["S99"] and "[S99]" not in trace.answer
    assert len(trace.citations) == 1


def test_bad_arguments_go_back_to_the_model_as_an_error(rag):
    seen = {}

    def final(messages, tools):
        tool_msg = [m for m in messages if m.role == "tool"][0]
        seen["is_error"] = tool_msg.is_error
        return reply("INSUFFICIENT_EVIDENCE")

    script = [reply(calls=[("search_papers", {"query": ""}), ("no_such_tool", {})]), final]
    _, trace = run(agent(rag, script))
    assert seen["is_error"] is True
    assert [s.error is not None for s in trace.steps if s.kind == "tool"] == [True, True]
    assert trace.status == "refused" and trace.refusal_reason == "model_insufficient_evidence"


def test_step_budget_forces_a_final_answer_without_tools(rag):
    llm_seen = []

    def loop_forever(messages, tools):
        llm_seen.append((tools is not None, messages[-1].content))
        if tools is None:
            return reply("Batch size 128 [S1].")
        return reply(calls=[("search_papers", {"query": "batch size"})])

    a = agent(rag, [loop_forever] * 3, max_steps=3)
    _, trace = run(a)
    assert [offered for offered, _ in llm_seen] == [True, True, False]
    assert llm_seen[-1][1] == BUDGET_PROMPT
    assert trace.budget_exhausted and trace.status == "answered"


def test_tool_call_budget(rag):
    script = [reply(calls=[("list_papers", {})] * 3), reply("INSUFFICIENT_EVIDENCE")]
    _, trace = run(agent(rag, script, max_tool_calls=2))
    errors = [s.error for s in trace.steps if s.kind == "tool"]
    assert errors == [None, None, "tool call budget exhausted"]


def test_provider_error_ends_the_run_with_status_error(rag):
    def boom(messages, tools):
        raise LLMError("rate limited")

    _, trace = run(agent(rag, [boom], llm_retries=0))
    assert trace.status == "error" and "rate limited" in trace.error
    assert trace.steps[-1].error


def test_scope_limits_search_and_ingest(rag):
    tools = Toolbox(rag, scope=["2222.00002"])
    out = tools.call("search_papers", {"query": "batch size"})
    assert {p["arxiv_id"] for p in out["passages"]} == {"2222.00002"}
    assert [p["arxiv_id"] for p in tools.call("list_papers", {})["papers"]] == ["2222.00002"]
    with pytest.raises(ValueError, match="limited"):
        tools.call("ingest_paper", {"arxiv_id": "1111.00001"})


def test_searching_a_paper_that_is_not_indexed_says_so(rag):
    args = {"query": "q", "arxiv_ids": ["2004.08909"]}
    with pytest.raises(ValueError, match=r"not indexed: \['2004.08909'\].*ingest_paper"):
        Toolbox(rag).call("search_papers", args)
    with pytest.raises(ValueError) as info:  # never point to a tool the run does not offer
        Toolbox(rag, allow_ingest=False).call("search_papers", args)
    assert "list_papers" in str(info.value) and "ingest_paper" not in str(info.value)


def test_ingest_can_be_disabled_and_is_limited(rag, monkeypatch):
    assert "ingest_paper" not in [s.name for s in Toolbox(rag, allow_ingest=False).specs()]
    with pytest.raises(ValueError, match="unknown tool"):
        Toolbox(rag, allow_ingest=False).call("ingest_paper", {"arxiv_id": "1111.00001"})

    calls = []

    class FakeIngestor:
        def ingest(self, ids):
            calls.append(ids)
            from paperrag.rag.ingest import IngestResult

            return [IngestResult("3333.00003", 1, "New", "ingested", {"section": 5})]

    monkeypatch.setattr(rag, "ingestor", lambda: FakeIngestor())
    tools = Toolbox(rag, max_ingest=1)
    assert tools.call("ingest_paper", {"arxiv_id": "3333.00003"})["status"] == "ingested"
    with pytest.raises(ValueError, match="limit"):
        tools.call("ingest_paper", {"arxiv_id": "4444.00004"})
    assert calls == [["3333.00003"]]


def test_search_arxiv_marks_indexed_papers(rag):
    found = [PaperMeta("1111.00001", 2, "Dense Retrieval Study"), PaperMeta("5555.00005", 1, "X")]
    tools = Toolbox(rag, arxiv_search=lambda q, max_results: found[:max_results])
    papers = tools.call("search_arxiv", {"query": "dense retrieval", "max_results": 9})["papers"]
    assert [(p["arxiv_id"], p["indexed"]) for p in papers] == [
        ("1111.00001v2", True),
        ("5555.00005v1", False),
    ]


def test_answer_engine_adapter_feeds_the_answer_evaluation(rag, tmp_path):
    store = FileTraceStore(tmp_path / "traces")
    script = [reply(calls=[("search_papers", {"query": "batch size"})]), reply("128 [S1].")]
    engine = AgentAnswerEngine(lambda: agent(rag, list(script)), store=store)
    a = engine.answer("What batch size?")
    assert not a.refused and a.citations[0]["arxiv_id"] == "1111.00001"
    assert a.meta["steps"] == 2 and a.meta["tool_calls"] == 1
    assert a.meta["usage"] == {"input_tokens": 200, "output_tokens": 40}
    saved = store.get(a.meta["run_id"])
    assert saved["status"] == "answered" and saved["totals"]["llm_calls"] == 2


def test_trace_store_rejects_path_traversal(tmp_path):
    with pytest.raises(KeyError):
        FileTraceStore(tmp_path).get("../../etc/passwd")


def test_build_agent_reads_settings(rag, monkeypatch):
    monkeypatch.setenv("AGENT_MAX_STEPS", "4")
    monkeypatch.setenv("AGENT_ALLOW_INGEST", "false")
    get_settings.cache_clear()
    a = build_agent(rag, FakeProvider(), get_settings())
    assert a.config.max_steps == 4 and not a.config.allow_ingest
    assert build_agent(rag, FakeProvider(), get_settings(), max_steps=2).config.max_steps == 2


@pytest.fixture
def client(rag, monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    get_settings.cache_clear()
    script = [reply(calls=[("search_papers", {"query": "batch size"})]), reply("128 [S1].")]
    app.dependency_overrides[rag_dependency] = lambda: rag
    app.dependency_overrides[llm_dependency] = lambda: FakeProvider(script=list(script))
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_api_streams_steps_and_serves_the_stored_trace(client):
    r = client.post("/v1/agent/runs", json={"question": "What batch size?"})
    evs = parse_sse(r.text)
    assert [n for n, _ in evs] == ["start", "step", "step", "step", "done"]
    done = evs[-1][1]
    assert done["status"] == "answered" and done["citations"][0]["label"] == "S1"
    run_id = done["run_id"]
    assert client.get(f"/v1/agent/runs/{run_id}").json()["answer"] == done["answer"]
    assert client.get("/v1/agent/runs").json()["runs"][0]["run_id"] == run_id
    assert client.get("/v1/agent/runs/nope").status_code == 404


def test_api_bad_arxiv_id_is_an_error_event(client):
    r = client.post("/v1/agent/runs", json={"question": "q", "arxiv_ids": ["not an id"]})
    assert parse_sse(r.text)[0][0] == "error"


def test_a_failed_model_call_is_retried_once(rag):
    def bad(messages, tools):
        raise LLMError("400 Parsing failed")

    _, trace = run(agent(rag, [bad, reply("INSUFFICIENT_EVIDENCE")]))
    assert trace.status == "refused"
    assert [s.error is not None for s in trace.steps] == [True, False]
    _, trace = run(agent(rag, [bad, bad]))
    assert trace.status == "error" and len(trace.steps) == 2


def test_the_prompt_names_ingest_paper_only_when_it_is_offered():
    from paperrag.agent.loop import system_prompt

    assert "ingest_paper" in system_prompt(True)
    off = system_prompt(False)
    assert "ingest_paper" not in off and "cannot be added" in off and "{" not in off
