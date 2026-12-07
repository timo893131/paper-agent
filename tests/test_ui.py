"""The UI pages that work without the API render the committed results without errors."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from paperrag.eval import browse  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


@pytest.fixture(autouse=True)
def ui_env(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "ui"))
    monkeypatch.setenv("PAPERRAG_RESULTS_DIR", str(RESULTS))
    monkeypatch.setenv("PAPERRAG_API_URL", "http://127.0.0.1:9")  # nothing listens there
    sys.modules.pop("common", None)


def test_results_browser_reads_every_committed_run():
    runs = browse.list_runs(RESULTS)
    kinds = {r["kind"] for r in runs}
    assert kinds == {"retrieval", "answer", "finetune"}
    for r in runs:
        if r["kind"] == "retrieval":
            assert len(browse.retrieval_table(r["path"])) == 12
        elif r["kind"] == "answer":
            s = browse.answer_summary(r["path"])
            assert s["metrics"] and browse.per_question(r["path"])
        if r["has_traces"]:
            for t in browse.eval_traces(r["path"]):
                assert browse.eval_trace(r["path"], t["run_id"])["steps"]


def test_compare_runs_marks_missing_answers():
    base = RESULTS / "answer" / "20261206-152257-0d2eccb"
    agent = RESULTS / "answer" / "20261207-071957-5630294-agent"
    rows = browse.compare_runs(base, agent)
    assert {r["id"] for r in rows} == {"q074", "q076", "q078", "q080", "q082"}
    assert browse.outcome(None) == "missing"


@pytest.mark.parametrize("page", ["evaluation.py", "traces.py"])
def test_page_renders_without_the_api(page):
    at = AppTest.from_file(str(ROOT / "ui" / "views" / page), default_timeout=30)
    at.run()
    assert not at.exception, at.exception


def test_pages_that_need_the_api_say_so():
    at = AppTest.from_file(str(ROOT / "ui" / "views" / "ask.py"), default_timeout=30)
    at.run()
    assert not at.exception and "not reachable" in at.error[0].value


def test_traces_page_renders_an_evaluation_trace():
    run = "20261207-071957-5630294-agent"
    trace = browse.eval_traces(RESULTS / "answer" / run)[0]
    at = AppTest.from_file(str(ROOT / "ui" / "views" / "traces.py"), default_timeout=30)
    at.session_state["trace_target"] = {"run_id": trace["run_id"], "eval_run": run}
    at.run()
    assert not at.exception, at.exception
    assert any(trace["question"] in m.value for m in at.markdown)


def test_traces_page_opens_a_trace_from_the_url():
    run = "20261207-071957-5630294-agent"
    trace = browse.eval_traces(RESULTS / "answer" / run)[-1]
    at = AppTest.from_file(str(ROOT / "ui" / "views" / "traces.py"), default_timeout=30)
    at.query_params["run"] = trace["run_id"]
    at.query_params["eval"] = run
    at.run()
    assert not at.exception, at.exception
    assert any(trace["question"] in m.value for m in at.markdown)
