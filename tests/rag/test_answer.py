import pytest

from paperrag.llm import LLMResponse, Usage
from paperrag.llm.fake import FakeProvider
from paperrag.rag.answer import SENTINEL, SYSTEM_PROMPT, AnswerEngine, build_prompt, check_citations

from .helpers import index_two_papers, memory_rag


def reply(text):
    return LLMResponse(
        text=text,
        tool_calls=[],
        usage=Usage(100, 20),
        provider="fake",
        model="fake-echo",
        stop_reason="end",
    )


@pytest.fixture
def rag(tmp_path):
    r = memory_rag(tmp_path)
    index_two_papers(r, tmp_path)
    return r


def events(engine, q, **kw):
    return list(engine.stream(q, **kw))


def test_check_citations_keeps_valid_and_strips_invalid():
    c = check_citations("Alpha is 0.5 [S2]. Beta is 3 [S1, S9]. Gamma [S7] .", n_sources=3)
    assert c.cited == [2, 1]
    assert c.invalid == ["S9", "S7"]
    assert c.answer == "Alpha is 0.5 [S2]. Beta is 3 [S1]. Gamma."


def test_check_citations_normalises_full_width_brackets():
    # gpt-oss writes 【S1】; seen in the answer evaluation, where it hid every citation.
    c = check_citations("Alpha【S1】. Beta［S2，S3］. Gamma 【 S9 】.", n_sources=3)
    assert c.cited == [1, 2, 3]
    assert c.invalid == ["S9"]
    assert c.answer == "Alpha[S1]. Beta[S2][S3]. Gamma."


def test_check_citations_normalises_other_variants_seen_from_gpt_oss():
    text = "A\u202f[\u200bS2]. B【S1†L10-L15】【S3†L9】. C (S1). D (see Section 2)."
    c = check_citations(text, n_sources=3)
    assert c.cited == [2, 1, 3]
    assert c.answer == "A\u202f[S2]. B[S1][S3]. C [S1]. D (see Section 2)."


def test_prompt_numbers_sources_with_paper_and_page(rag):
    hits = rag.retriever().retrieve("batch size", k=2).hits
    prompt = build_prompt("What batch size?", hits)
    assert prompt.startswith("Sources:\n\n[S1] Dense Retrieval Study (arXiv:1111.00001, p.2")
    assert "[S2]" in prompt and prompt.endswith("Question: What batch size?")


def test_answer_stream_with_citations(rag):
    llm = FakeProvider(script=[reply("The batch size was 128 [S1]. Unrelated claim [S5].")])
    evs = events(rag.answer_engine(llm), "What batch size was the retriever trained with?")
    names = [n for n, _ in evs]
    assert names[0] == "retrieval" and names[-2:] == ["citations", "done"]
    assert "token" in names
    cites = dict(evs)["citations"]
    assert [c["label"] for c in cites["citations"]] == ["S1"]
    assert cites["citations"][0]["page_start"] == 2
    assert cites["invalid"] == ["S5"]  # top_k is 4, so S5 does not exist
    done = evs[-1][1]
    assert done["refused"] is False and "[S5]" not in done["answer"]
    assert done["usage"] == {"input_tokens": 100, "output_tokens": 20, "cache_read_tokens": 0}
    assert done["cost_usd"] == 0.0 and done["latency_ms"] >= done["llm_ms"]
    # The model saw the rules and the numbered sources.
    msgs = llm.calls[0][0]
    assert msgs[0].content == SYSTEM_PROMPT and "[S1]" in msgs[1].content


def test_model_level_refusal_is_not_streamed(rag):
    llm = FakeProvider(script=[reply(SENTINEL)])
    evs = events(rag.answer_engine(llm), "What is the capital of France?")
    names = [n for n, _ in evs]
    assert "token" not in names  # the sentinel is held back, never shown to the user
    assert names[-2:] == ["refusal", "done"]
    assert evs[-1][1]["refusal_reason"] == "model_insufficient_evidence"


def test_retrieval_level_refusal_skips_the_llm(tmp_path):
    rag = memory_rag(tmp_path, min_score=0.9)
    index_two_papers(rag, tmp_path)
    llm = FakeProvider()
    evs = events(rag.answer_engine(llm), "chocolate cake recipe")
    assert [n for n, _ in evs] == ["retrieval", "refusal", "done"]
    assert evs[1][1]["reason"] == "low_retrieval_score"
    assert llm.calls == []  # no tokens spent


def test_no_results_refuses(rag):
    engine = rag.answer_engine(FakeProvider())
    evs = events(engine, "the and of", mode="bm25", rerank=False)
    assert evs[1][1]["reason"] == "no_results"


def test_default_fake_answers_extractively_from_sources(rag):
    ans = rag.answer_engine(FakeProvider()).answer("retriever batch size")
    assert not ans.refused
    assert "[S1]" in ans.answer and ans.citations[0]["arxiv_id"] == "1111.00001"


def test_engine_respects_top_k(rag):
    engine = AnswerEngine(rag.retriever(), FakeProvider(), k=1)
    ev = next(iter(engine.stream("batch size")))
    assert len(ev[1]["hits"]) == 1
