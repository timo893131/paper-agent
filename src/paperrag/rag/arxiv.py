"""arXiv metadata and PDF download.

Papers are pinned to an explicit version (e.g. 2005.11401v4) so a re-run downloads the same
PDF; the SHA256 of every downloaded file is recorded. Requests go through the public export
API and arxiv.org/pdf with a pause between calls, as arXiv's API terms ask for.
"""

from __future__ import annotations

import hashlib
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import httpx

API_URL = "https://export.arxiv.org/api/query"
PDF_URL = "https://arxiv.org/pdf/{id}"
USER_AGENT = "paperrag/0.2 (research-paper RAG demo)"
_ATOM = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
# New-style ids (2005.11401, 2401.12345v2) and old-style (cs/0112017v1).
ID_RE = re.compile(r"^(?P<base>\d{4}\.\d{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/\d{7})(?:v(?P<v>\d+))?$")
_MIN_INTERVAL_S = 3.0
_last_call = 0.0


class ArxivError(RuntimeError):
    pass


@dataclass
class PaperMeta:
    arxiv_id: str  # base id, no version
    version: int
    title: str
    authors: list[str] = field(default_factory=list)
    published: str = ""
    abstract: str = ""
    categories: list[str] = field(default_factory=list)

    @property
    def versioned_id(self) -> str:
        return f"{self.arxiv_id}v{self.version}"


def parse_id(raw: str) -> tuple[str, int | None]:
    """'arXiv:2005.11401v4', 'https://arxiv.org/abs/2005.11401' -> ('2005.11401', 4 | None)."""
    s = raw.strip()
    s = re.sub(r"^(?:arxiv:|https?://arxiv\.org/(?:abs|pdf)/)", "", s, flags=re.I)
    s = s.removesuffix(".pdf")
    m = ID_RE.match(s)
    if not m:
        raise ArxivError(f"not an arXiv id: {raw!r}")
    return m["base"], int(m["v"]) if m["v"] else None


def _throttle() -> None:
    global _last_call
    wait = _last_call + _MIN_INTERVAL_S - time.monotonic()
    if wait > 0:
        time.sleep(wait)
    _last_call = time.monotonic()


def _client(client: httpx.Client | None) -> httpx.Client:
    return client or httpx.Client(
        headers={"User-Agent": USER_AGENT}, timeout=60, follow_redirects=True
    )


def _text(el: ET.Element | None) -> str:
    return " ".join((el.text or "").split()) if el is not None else ""


def parse_feed(xml: str) -> list[PaperMeta]:
    root = ET.fromstring(xml)
    out = []
    for entry in root.findall("a:entry", _ATOM):
        url = _text(entry.find("a:id", _ATOM))
        if "/abs/" not in url:  # the API returns an "Error" entry for bad ids
            raise ArxivError(_text(entry.find("a:summary", _ATOM)) or "arXiv API error")
        base, version = parse_id(url.split("/abs/", 1)[1])
        out.append(
            PaperMeta(
                arxiv_id=base,
                version=version or 1,
                title=_text(entry.find("a:title", _ATOM)),
                authors=[_text(a.find("a:name", _ATOM)) for a in entry.findall("a:author", _ATOM)],
                published=_text(entry.find("a:published", _ATOM))[:10],
                abstract=_text(entry.find("a:summary", _ATOM)),
                categories=[c.get("term", "") for c in entry.findall("a:category", _ATOM)],
            )
        )
    return out


def fetch_metadata(ids: list[str], client: httpx.Client | None = None) -> list[PaperMeta]:
    """Metadata for ids, in the order given. An id without a version resolves to the latest."""
    if not ids:
        return []
    c = _client(client)
    _throttle()
    resp = c.get(API_URL, params={"id_list": ",".join(ids), "max_results": len(ids)})
    resp.raise_for_status()
    # The API does not promise to return entries in id_list order: match on the base id.
    by_base = {m.arxiv_id: m for m in parse_feed(resp.text)}
    out = []
    for raw in ids:
        base, version = parse_id(raw)
        if base not in by_base:
            raise ArxivError(f"arXiv returned no entry for {raw}")
        meta = PaperMeta(**{**by_base[base].__dict__})
        if version is not None:
            meta.version = version  # keep the pinned version, not the latest
        out.append(meta)
    return out


def search(
    query: str, max_results: int = 10, client: httpx.Client | None = None
) -> list[PaperMeta]:
    """Full-text search over arXiv (title, abstract, authors), most relevant first."""
    c = _client(client)
    _throttle()
    resp = c.get(
        API_URL,
        params={"search_query": f"all:{query}", "max_results": max_results, "sortBy": "relevance"},
    )
    resp.raise_for_status()
    return parse_feed(resp.text)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download_pdf(versioned_id: str, dest_dir: Path, client: httpx.Client | None = None) -> Path:
    """Download (or reuse a cached copy of) one PDF. Returns its path."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    path = dest_dir / f"{versioned_id.replace('/', '_')}.pdf"
    if path.exists() and path.stat().st_size > 0:
        return path
    c = _client(client)
    _throttle()
    resp = c.get(PDF_URL.format(id=versioned_id))
    resp.raise_for_status()
    if not resp.content.startswith(b"%PDF"):
        raise ArxivError(f"{versioned_id}: response is not a PDF")
    tmp = path.with_suffix(".part")
    tmp.write_bytes(resp.content)
    tmp.replace(path)
    return path
