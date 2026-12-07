"""Query log: plain RAG answers stored as traces next to agent runs, with statistics."""

from paperrag.agent.trace import Step, Trace
from paperrag.querylog import FileStore, stats, summary

from ..test_api import parse_sse
from .test_api_rag import client  # noqa: F401  (fixture)


def test_ask_is_logged_as_a_trace_with_retrieval_and_llm_steps(client):  # noqa: F811
    c, _ = client
    evs = parse_sse(c.post("/v1/ask", json={"question": "What batch size?"}).text)
    done = evs[-1][1]
    run_id = done["run_id"]
    trace = c.get(f"/v1/traces/{run_id}").json()
    assert trace["kind"] == "ask" and trace["status"] == "answered"
    assert [s["kind"] for s in trace["steps"]] == ["retrieval", "llm"]
    retrieval = trace["steps"][0]
    assert retrieval["name"] == "hybrid+rerank" and retrieval["output"]["passages"]
    assert trace["answer"] == done["answer"] and trace["citations"]
    assert trace["totals"]["llm_calls"] == 1 and trace["totals"]["http_attempts"] is None
    assert trace["config"]["strategy"] == "section"

    runs = c.get("/v1/traces", params={"kind": "ask"}).json()["runs"]
    assert runs[0]["run_id"] == run_id and runs[0]["input_tokens"] > 0
    assert c.get("/v1/traces", params={"kind": "agent"}).json()["runs"] == []
    s = c.get("/v1/traces/stats").json()
    assert s["window"] == 1 and s["by_kind"]["ask"]["status"] == {"answered": 1}
    assert c.get("/v1/traces/../../etc").status_code == 404


def test_a_retrieval_refusal_is_logged_without_an_llm_step(client):  # noqa: F811
    c, rag = client
    rag.min_score = 1e9  # every question falls below the threshold
    done = parse_sse(c.post("/v1/ask", json={"question": "batch size"}).text)[-1][1]
    trace = c.get(f"/v1/traces/{done['run_id']}").json()
    assert trace["status"] == "refused" and trace["refusal_reason"] == "low_retrieval_score"
    assert [s["kind"] for s in trace["steps"]] == ["retrieval"]


def _trace(run_id, kind, status, latency, cost, http=None):
    t = Trace(run_id, "q", "2026-12-07T00:00:00+00:00", "p", "m", {}, kind=kind)
    t.status, t.latency_ms = status, latency
    usage = {"input_tokens": 10, "output_tokens": 2, "cache_read_tokens": 0}
    t.steps.append(Step(1, "llm", "m", 5.0, {}, {}, usage=usage, cost_usd=cost, http=http))
    return t


def test_stats_never_guess_missing_values(tmp_path):
    store = FileStore(tmp_path)
    http = {"attempts": 3, "rate_limited": 2, "server_errors": 0, "retry_wait_ms": 1500.0}
    store.save(_trace("a1", "ask", "answered", 100.0, 0.001))
    store.save(_trace("a2", "ask", "answered", 300.0, None, http=http))
    store.save(_trace("a3", "ask", "refused", 50.0, 0.001))
    store.save(_trace("g1", "agent", "answered", 9000.0, 0.002))
    rows = store.list()
    assert len(rows) == 4 and len(store.list(kind="ask", status="answered")) == 2
    s = stats(rows)
    ask = s["ask"]
    assert ask["runs"] == 3 and ask["status"] == {"answered": 2, "refused": 1}
    assert ask["answered_latency_ms_p50"] == 200.0  # refused runs are not in latency
    assert ask["cost_usd"] is None  # one call has no price: no partial sum
    assert ask["runs_with_http_stats"] == 1 and ask["runs_rate_limited"] == 1
    assert ask["retry_wait_ms"] == 1500.0
    assert s["agent"]["cost_usd"] == 0.002


def test_summary_of_an_old_trace_without_kind_is_agent():
    assert summary({"run_id": "x", "totals": {}})["kind"] == "agent"
