from pathlib import Path

import numpy as np

from paperrag.eval.corpus import load_corpus
from paperrag.finetune import data as D
from paperrag.finetune.split import (
    Split,
    SplitPaper,
    check_disjoint,
    choose,
    dump_split,
    load_split,
)
from paperrag.rag.arxiv import PaperMeta


def meta(i, title="Dense retrieval study", year="2021"):
    return PaperMeta(f"2101.{i:05d}", 1, title, published=f"{year}-01-01")


# ---- split --------------------------------------------------------------------------------
def test_pinned_split_is_disjoint_from_the_evaluation_corpus():
    root = Path(__file__).resolve().parents[1]
    split = load_split(root / "evals/finetune_split.yaml")
    test_ids = {p.arxiv_id for p in load_corpus(root / "evals/corpus.yaml")}
    assert check_disjoint(split, test_ids) == []
    assert len(split.train) >= 100 and len(split.val) >= 10


def test_choose_skips_test_papers_surveys_old_papers_and_repeats():
    candidates = {
        "a": [meta(1), meta(2, "A Survey of RAG"), meta(3), meta(4, year="2015")],
        "b": [meta(1), meta(5), meta(6), meta(7)],
    }
    split = choose(candidates, exclude_ids={"2101.00003"}, n_train=3, n_val=1)
    ids = [p.arxiv_id for p in split.train + split.val]
    assert sorted(ids) == ["2101.00001", "2101.00005", "2101.00006", "2101.00007"]
    assert len(split.val) == 1 and not {p.arxiv_id for p in split.val} & {
        p.arxiv_id for p in split.train
    }


def test_check_disjoint_reports_overlaps(tmp_path):
    p = SplitPaper("2101.00001", 1, "t")
    split = Split(train=[p, p], val=[p])
    problems = check_disjoint(split, {"2101.00001"})
    assert any("duplicate" in x for x in problems)
    assert any("overlaps the evaluation corpus" in x for x in problems)
    assert any("train and val overlap" in x for x in problems)
    dump_split(Split([p], [SplitPaper("2101.00002", 3, "u")]), tmp_path / "s.yaml")
    assert load_split(tmp_path / "s.yaml").val[0].versioned_id == "2101.00002v3"


# ---- passages and query filters -------------------------------------------------------------
def passage(i, paper="p1", text=None, section="2 Method"):
    text = text or " ".join(f"word{j}" for j in range(60)) + f" unique{i}"
    return D.Passage(f"{paper}#section-{i:04d}", paper, "A Paper", section, text)


def test_usable_and_sample_are_deterministic():
    ps = [passage(i) for i in range(10)] + [
        passage(20, text="short text"),
        passage(21, text="1 2 3 4 5 6 " * 20),  # a table
        passage(22, section="Acknowledgments"),
    ]
    assert [D.usable(p) for p in ps[-3:]] == [False, False, False]
    a = D.sample(ps, 4, seed=1)
    assert [p.id for p in a] == [p.id for p in D.sample(ps, 4, seed=1)]
    assert len(a) == 4 and all(D.usable(p) for p in a)


def test_clean_query():
    assert D.clean_query('Question: "What is RAG?"\nExtra line') == "What is RAG?"
    assert D.clean_query("1. How large is the index?") == "How large is the index?"


def test_make_pairs_filters_and_counts_reasons():
    p = passage(1, text="RAG combines a retriever with a generator " + "x " * 50)
    raws = [
        "How does retrieval-augmented generation combine a retriever and a generator?",
        "What does this paper propose?",
        "Why?",
        "How does RAG combine a retriever with a generator x x x x?",  # copies 8 words
        "What do the methods in [7] do for query expansion?",
        "What batch size does E5 use for contrastive pre-training?",  # near a test question
        "How does retrieval-augmented generation combine a retriever and a generator?",
    ]
    pairs, reasons = D.make_pairs(
        [p] * len(raws), raws, ["What batch size does E5 use for contrastive pre-training?"]
    )
    assert [x.query for x in pairs] == [raws[0]]
    assert reasons == {
        "kept": 1,
        "refers_to_passage": 1,
        "length": 1,
        "copies_passage": 1,
        "cites_reference": 1,
        "near_test_question": 1,
        "duplicate": 1,
    }


def test_mine_negatives_skips_same_paper_and_likely_false_negatives():
    ps = [passage(0, "p1"), passage(1, "p1"), passage(2, "p2"), passage(3, "p3")]
    pairs = [D.Pair("q?", ps[0].id, "p1")]
    vecs = {  # unit vectors: same-paper p1#1 closest, p2 nearly identical to positive
        ps[0].document: [1.0, 0.0, 0.0],
        ps[1].document: [0.99, 0.141, 0.0],
        ps[2].document: [0.98, 0.0, 0.199],
        ps[3].document: [0.6, 0.8, 0.0],
    }

    def docs(texts):
        return np.array([vecs[t] for t in texts])

    def queries(texts):
        return np.array([[1.0, 0.0, 0.0] for _ in texts])

    stats = D.mine_negatives(pairs, ps, queries, docs)
    assert pairs[0].negative_id == ps[3].id
    assert stats == {"skipped_as_likely_false_negative": 1, "with_negative": 1}
