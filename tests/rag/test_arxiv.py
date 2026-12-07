import httpx
import pytest

from paperrag.rag import arxiv


def feed(*entries):
    body = "".join(
        f"""<entry><id>http://arxiv.org/abs/{eid}</id><title>{title}
        </title><summary>Abstract of {title}.</summary><published>2020-05-22T17:00:00Z</published>
        <author><name>Ada Lovelace</name></author><author><name>Alan Turing</name></author>
        <category term="cs.CL"/></entry>"""
        for eid, title in entries
    )
    return f'<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom">{body}</feed>'


@pytest.fixture(autouse=True)
def no_throttle(monkeypatch):
    monkeypatch.setattr(arxiv, "_MIN_INTERVAL_S", 0.0)
    monkeypatch.setattr(arxiv, "_BACKOFF_S", 0.0)


def test_rate_limits_are_retried_with_backoff():
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) < 3:
            return httpx.Response(429 if len(calls) == 1 else 503, headers={"retry-after": "0"})
        return httpx.Response(200, text=feed(("http://arxiv.org/abs/2005.11401v4", "RAG")))

    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert arxiv.search("rag", client=client)[0].arxiv_id == "2005.11401"
    assert len(calls) == 3


def test_client_errors_are_not_retried():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(400)

    with pytest.raises(httpx.HTTPStatusError):
        arxiv.search("rag", client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2005.11401", ("2005.11401", None)),
        ("arXiv:2005.11401v4", ("2005.11401", 4)),
        ("https://arxiv.org/abs/2401.12345v2", ("2401.12345", 2)),
        ("https://arxiv.org/pdf/2401.12345v2.pdf", ("2401.12345", 2)),
        ("cs/0112017v1", ("cs/0112017", 1)),
    ],
)
def test_parse_id(raw, expected):
    assert arxiv.parse_id(raw) == expected


def test_parse_id_rejects_garbage():
    with pytest.raises(arxiv.ArxivError):
        arxiv.parse_id("not-an-id")


def test_fetch_metadata_matches_by_id_not_order_and_keeps_pinned_version():
    seen = []

    def handler(request):
        seen.append(request)
        # The API returned entries in a different order (this really happens).
        return httpx.Response(200, text=feed(("2004.04906v3", "DPR"), ("2005.11401v4", "RAG")))

    client = httpx.Client(transport=httpx.MockTransport(handler))
    metas = arxiv.fetch_metadata(["2005.11401v2", "2004.04906"], client=client)
    assert [(m.arxiv_id, m.version, m.title) for m in metas] == [
        ("2005.11401", 2, "RAG"),  # pinned version wins over the latest
        ("2004.04906", 3, "DPR"),  # unpinned resolves to the latest
    ]
    assert metas[0].authors == ["Ada Lovelace", "Alan Turing"]
    assert metas[0].published == "2020-05-22"
    assert seen[0].url.params["id_list"] == "2005.11401v2,2004.04906"


def test_fetch_metadata_raises_for_missing_entry():
    client = httpx.Client(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, text=feed(("2004.04906v3", "DPR")))
        )
    )
    with pytest.raises(arxiv.ArxivError, match="no entry"):
        arxiv.fetch_metadata(["2005.11401"], client=client)


def test_download_pdf_caches_and_validates(tmp_path):
    calls = []

    def handler(request):
        calls.append(str(request.url))
        if "bad" in str(request.url):
            return httpx.Response(200, content=b"<html>captcha</html>")
        return httpx.Response(200, content=b"%PDF-1.7 fake")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    path = arxiv.download_pdf("2005.11401v4", tmp_path, client=client)
    assert path.read_bytes().startswith(b"%PDF")
    arxiv.download_pdf("2005.11401v4", tmp_path, client=client)
    assert calls == ["https://arxiv.org/pdf/2005.11401v4"]  # second call served from cache
    assert len(arxiv.sha256(path)) == 64
    with pytest.raises(arxiv.ArxivError, match="not a PDF"):
        arxiv.download_pdf("bad.00001v1", tmp_path, client=client)
