import csv
import json

import pytest

from paperrag.eval.answers import parse_judge, rule_grades, summarize
from paperrag.eval.metrics import (
    bootstrap_ci,
    ndcg_at_k,
    percentile,
    recall_at_k,
    reciprocal_rank,
)
from paperrag.eval.questions import (
    Evidence,
    GoldSpan,
    Locator,
    Question,
    dump_questions,
    load_questions,
    overlaps,
    validate,
)
from paperrag.eval.retrieval import calibrate, split_dev_test
from paperrag.eval.review import sample, summarize_review, write_sample
from paperrag.rag.pdf import parse_pdf
from tests.rag.helpers import make_pdf


# ---- metrics -------------------------------------------------------------------------------
def test_recall_counts_evidence_items_not_chunks():
    # two evidence items; result 1 covers item 0, result 3 covers item 1
    hits = [{0}, set(), {1}, {0}]
    assert recall_at_k(hits, 2, 1) == 0.5
    assert recall_at_k(hits, 2, 3) == 1.0
    assert recall_at_k([], 2, 5) == 0.0
    assert recall_at_k(hits, 0, 5) == 0.0


def test_mrr_and_ndcg():
    assert reciprocal_rank([False, False, True]) == pytest.approx(1 / 3)
    assert reciprocal_rank([False] * 10 + [True]) == 0.0  # beyond k
    assert ndcg_at_k([True, False], 1) == 1.0
    # one relevant chunk at rank 2 out of 1 in the index: 1/log2(3)
    assert ndcg_at_k([False, True], 1) == pytest.approx(0.6309, abs=1e-4)
    # two relevant chunks exist but only one retrieved first: dcg 1, ideal 1 + 1/log2(3)
    assert ndcg_at_k([True, False], 2) == pytest.approx(1 / 1.6309, abs=1e-4)
    assert ndcg_at_k([False], 0) == 0.0


def test_bootstrap_and_percentile():
    lo, hi = bootstrap_ci([1.0] * 10)
    assert lo == hi == 1.0
    lo, hi = bootstrap_ci([0.0, 1.0] * 20)
    assert lo < 0.5 < hi
    assert percentile([1, 2, 3, 4], 0.5) == 2.5
    assert percentile([5], 0.95) == 5


# ---- locating quotes ------------------------------------------------------------------------
@pytest.fixture
def paper(tmp_path):
    path = make_pdf(
        tmp_path / "p.pdf",
        [
            [("h", "1 Introduction"), ("p", "Dense retrievers use dual encoders trained on QA.")],
            [("h", "2 Method"), ("p", "We split each article into 100-word chunks for indexing.")],
        ],
    )
    return parse_pdf(path)


def test_locator_ignores_whitespace_case_and_typography(paper):
    loc = Locator(paper)
    start, end = loc.find("use DUAL   encoders\ntrained")
    assert paper.text[start:end].lower().startswith("use")
    assert paper.page_at(start) == 1
    hit = loc.find("100–word chunks for indexing")  # en dash folded to hyphen
    assert hit and paper.page_at(hit[0]) == 2
    assert loc.find("not in the paper at all") is None


def test_overlap_needs_half_of_the_quote():
    span = GoldSpan("x", 100, 200)
    assert overlaps(span, "x", 150, 400)
    assert not overlaps(span, "x", 160, 400)
    assert not overlaps(span, "y", 0, 1000)


# ---- validation -----------------------------------------------------------------------------
def q(id, type="single", ev=None, absent=(), question=None, answer="An answer."):
    return Question(
        id,
        type,
        question or f"What is described in question {id} about retrieval?",
        answer,
        ev if ev is not None else [Evidence("p", 2, "split each article into 100-word chunks")],
        list(absent),
    )


def test_validate_offline_rules():
    qs = [
        q("q1"),
        q("q1"),  # duplicate id
        q("q2", ev=[]),  # no evidence
        q("q3", type="comparison"),  # one paper only
        q("q4", ev=[Evidence("zz", 1, "a quote of enough words here")]),  # unknown paper
        q("q5", ev=[Evidence("p", 1, "too short")]),
        q("q6", answer="split each article into 100-word chunks"),  # answer copies quote
        q("q7", type="unanswerable", ev=[]),  # no absent terms
    ]
    problems = "\n".join(validate(qs, {"p"}))
    for needle in [
        "q1: duplicate id",
        "q2: answerable question without evidence",
        "q3: comparison question needs evidence from 2+ papers",
        "q4: zz is not in the corpus",
        "q5: quote too short",
        "q6: answer is a verbatim copy",
        "q7: unanswerable question needs absent_terms",
    ]:
        assert needle in problems


def test_validate_with_locators(paper):
    locs = {"p": Locator(paper)}
    good = q("q1")
    wrong_page = q("q2", ev=[Evidence("p", 1, "split each article into 100-word chunks")])
    missing = q("q3", ev=[Evidence("p", 2, "this sentence does not exist anywhere")])
    present = q("q4", type="unanswerable", ev=[], absent=["dual encoders"])
    absent = q("q5", type="unanswerable", ev=[], absent=["Matryoshka"])
    problems = validate([good, wrong_page, missing, present, absent], {"p"}, locs)
    assert not [p for p in problems if p.startswith(("q1:", "q5:"))]
    assert any(p.startswith("q2: quote is on page [2]") for p in problems)
    assert any(p.startswith("q3: quote not found") for p in problems)
    assert any(p.startswith("q4: absent term") for p in problems)


def test_near_duplicate_questions_are_flagged():
    a = q("q1", question="What batch size does E5 use for pre-training?")
    b = q("q2", question="What batch size does E5 use for pre-training ?")
    assert any("near-duplicate" in p for p in validate([a, b], {"p"}))


def test_questions_round_trip(tmp_path):
    qs = [q("q1"), q("q2", type="unanswerable", ev=[], absent=["SPLADE"])]
    dump_questions(qs, tmp_path / "q.jsonl")
    assert load_questions(tmp_path / "q.jsonl") == qs


# ---- refusal calibration ---------------------------------------------------------------------
def test_calibration_picks_threshold_on_dev_and_reports_test():
    qs = [q(f"a{i}") for i in range(6)] + [
        q(f"u{i}", type="unanswerable", ev=[], absent=["x"]) for i in range(4)
    ]
    dev, test = split_dev_test(qs)
    assert len(dev) == 5 and len(test) == 5 and not dev & test
    rows = [{"id": f"a{i}", "type": "single", "top_score": 5.0 + i} for i in range(6)]
    rows += [{"id": f"u{i}", "type": "unanswerable", "top_score": -3.0 + i} for i in range(4)]
    cal = calibrate(rows, dev, test)
    assert 0.0 <= cal["threshold"] <= 5.0
    assert cal["dev"]["balanced_accuracy"] == 1.0
    assert cal["test"]["false_refusal_rate"] == 0.0
    assert cal["test"]["correct_refusal_rate"] == 1.0


# ---- answer grading --------------------------------------------------------------------------
def test_parse_judge_tolerates_fences_and_rejects_bad_labels():
    text = 'Here you go:\n```json\n{"correctness": "partial", "claims": [{"claim": "c", "supported": true}, "junk"]}\n```'  # noqa: E501
    data = parse_judge(text)
    assert data["correctness"] == "partial" and len(data["claims"]) == 1
    with pytest.raises(ValueError):
        parse_judge('{"correctness": "great"}')
    with pytest.raises(ValueError):
        parse_judge("no json here")


def test_rule_grades_against_gold_spans():
    gold = [GoldSpan("p", 100, 200), GoldSpan("r", 0, 50)]
    cites = [
        {"arxiv_id": "p", "char_start": 90, "char_end": 300},  # covers gold 0
        {"arxiv_id": "p", "char_start": 400, "char_end": 600},  # off-gold
    ]
    g = rule_grades(cites, gold)
    assert g == {"citation_precision": 0.5, "evidence_recall": 0.5}
    assert rule_grades([], gold) == {"citation_precision": 0.0, "evidence_recall": 0.0}


def test_answer_summary_counts_refusals_and_judgements():
    base = {"invalid_citations": [], "latency_ms": 100.0, "first_token_ms": 50.0}
    rows = [
        base | {"id": "1", "type": "single", "refused": False, "citation_precision": 1.0,
                "evidence_recall": 1.0, "correctness": "correct", "faithfulness": 1.0},
        base | {"id": "2", "type": "single", "refused": True, "refusal_reason": "low_retrieval_score"},  # noqa: E501
        base | {"id": "3", "type": "unanswerable", "refused": True, "refusal_reason": "model_insufficient_evidence"},  # noqa: E501
        base | {"id": "4", "type": "unanswerable", "refused": False},
    ]  # fmt: skip
    s = summarize(rows)
    assert s["false_refusal_rate"]["value"] == 0.5
    assert s["correct_refusal_rate"]["value"] == 0.5
    assert s["correct"]["value"] == 1.0 and s["correct"]["n"] == 1
    assert s["answerable_correct_overall"]["value"] == 0.5
    assert s["refusal_reasons"] == {"low_retrieval_score": 1, "model_insufficient_evidence": 1}


# ---- human review sample ---------------------------------------------------------------------
def test_review_sample_is_stratified_and_reproducible(tmp_path):
    qs = [q(f"s{i:02d}") for i in range(20)] + [
        q(f"u{i}", type="unanswerable", ev=[], absent=["x"]) for i in range(5)
    ]
    a = sample(qs, 0.2, seed=1)
    assert [x.id for x in a] == [x.id for x in sample(qs, 0.2, seed=1)]
    assert sum(x.type == "single" for x in a) == 4 and sum(x.type == "unanswerable" for x in a) == 1

    path = write_sample(qs, tmp_path / "r.csv", 0.2, 1, versions={"p": 3})
    rows = list(csv.DictReader(path.open()))
    assert "arxiv.org/pdf/pv3#page=2" in rows[0]["pdf_links"]
    rows[0]["question_clear"] = "y"
    rows[0]["answer_correct"] = "n"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    review = summarize_review(path)
    assert review["question_clear"] == {"yes": 1, "filled": 1}
    assert review["questions_needing_fix"] == [rows[0]["id"]]
    json.dumps(review)


# ---- answer run: resume after an exhausted quota ----------------------------------------------
class StubEngine:
    def __init__(self, fail_after: int):
        self.calls, self.fail_after = 0, fail_after

    def answer(self, question):
        from paperrag.rag.answer import Answer

        self.calls += 1
        if self.calls > self.fail_after:
            return Answer(question, "", False, None, [], [], None, {"error": "429 TPD"})
        return Answer(question, "Yes [S1].", False, None, [], [], None, {"latency_ms": 1.0})


class StubJudge:
    def __init__(self):
        self.calls = 0

    def complete(self, messages, tools=None, max_tokens=None):
        from paperrag.llm import LLMResponse, Usage

        self.calls += 1
        text = '{"correctness": "correct", "claims": [{"claim": "c", "supported": true}]}'
        return LLMResponse(text, [], Usage(10, 5), "fake", "judge", "end")


def test_answer_run_stops_on_quota_and_resumes_without_regenerating(tmp_path, paper):
    from paperrag.eval import answers

    locs = {"p": Locator(paper)}
    qs = [q(f"q{i}") for i in range(4)]
    first = answers.run(StubEngine(fail_after=2), None, qs, locs, tmp_path, {"run": 1}, print)
    assert not first["complete"] and first["missing_answers"] == ["q2", "q3"]

    # judge-only pass on the saved answers: no generation at all
    engine, judge_llm = StubEngine(fail_after=0), StubJudge()
    second = answers.run(engine, judge_llm, qs, locs, tmp_path, {"run": 2}, print, generate=False)
    assert engine.calls == 0 and judge_llm.calls == 2
    assert second["missing_answers"] == ["q2", "q3"] and second["unjudged"] == []

    # quota back: only the two missing questions are generated, then judged
    engine = StubEngine(fail_after=10)
    third = answers.run(engine, judge_llm, qs, locs, tmp_path, {"run": 3}, print)
    assert engine.calls == 2 and judge_llm.calls == 4
    assert third["complete"] and third["overall"]["correct"]["value"] == 1.0
    cfg = json.loads((tmp_path / "config.json").read_text())
    assert cfg["run"] == 1 and len(cfg["resumes"]) == 2
