"""Which papers are ingested, with their metadata and the SHA256 of the exact PDF indexed."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Protocol

import psycopg
from psycopg.rows import dict_row


@dataclass
class PaperRecord:
    arxiv_id: str
    version: int
    title: str
    authors: list[str]
    published: str
    abstract: str
    pdf_sha256: str
    n_pages: int
    chunks: dict[str, int] = field(default_factory=dict)  # strategy -> chunk count
    ingested_at: str = field(
        default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds")
    )


class Catalog(Protocol):
    def upsert(self, rec: PaperRecord) -> None: ...
    def get(self, arxiv_id: str) -> PaperRecord | None: ...
    def list(self) -> list[PaperRecord]: ...
    def delete(self, arxiv_id: str) -> None: ...


class MemoryCatalog:
    def __init__(self):
        self._rows: dict[str, PaperRecord] = {}

    def upsert(self, rec: PaperRecord) -> None:
        self._rows[rec.arxiv_id] = rec

    def get(self, arxiv_id: str) -> PaperRecord | None:
        return self._rows.get(arxiv_id)

    def list(self) -> list[PaperRecord]:
        return sorted(self._rows.values(), key=lambda r: r.arxiv_id)

    def delete(self, arxiv_id: str) -> None:
        self._rows.pop(arxiv_id, None)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS {table} (
    arxiv_id    text PRIMARY KEY,
    version     integer NOT NULL,
    title       text NOT NULL,
    authors     jsonb NOT NULL,
    published   text NOT NULL,
    abstract    text NOT NULL,
    pdf_sha256  text NOT NULL,
    n_pages     integer NOT NULL,
    chunks      jsonb NOT NULL,
    ingested_at timestamptz NOT NULL
)
"""


class PostgresCatalog:
    def __init__(self, dsn: str, table: str = "papers"):
        if not table.isidentifier():
            raise ValueError(f"bad table name: {table!r}")
        self.dsn = dsn
        self.table = table  # "eval_papers" keeps the evaluation corpus out of the app's list
        with psycopg.connect(dsn) as conn:
            conn.execute(_SCHEMA.format(table=table))

    def _conn(self):
        return psycopg.connect(self.dsn, row_factory=dict_row)

    def upsert(self, rec: PaperRecord) -> None:
        row = asdict(rec)
        row["authors"] = json.dumps(rec.authors)
        row["chunks"] = json.dumps(rec.chunks)
        cols = list(row)  # fixed dataclass field names, never user input
        values = ", ".join(f"%({c})s" for c in cols)
        updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in cols if c != "arxiv_id")
        sql = (
            f"INSERT INTO {self.table} ({', '.join(cols)}) VALUES ({values}) "
            f"ON CONFLICT (arxiv_id) DO UPDATE SET {updates}"
        )
        with self._conn() as conn:
            conn.execute(sql, row)

    @staticmethod
    def _rec(row: dict) -> PaperRecord:
        row = dict(row)
        row["ingested_at"] = row["ingested_at"].isoformat(timespec="seconds")
        return PaperRecord(**row)

    def get(self, arxiv_id: str) -> PaperRecord | None:
        with self._conn() as conn:
            sql = f"SELECT * FROM {self.table} WHERE arxiv_id = %s"
            row = conn.execute(sql, (arxiv_id,)).fetchone()
        return self._rec(row) if row else None

    def list(self) -> list[PaperRecord]:
        with self._conn() as conn:
            return [
                self._rec(r) for r in conn.execute(f"SELECT * FROM {self.table} ORDER BY arxiv_id")
            ]

    def delete(self, arxiv_id: str) -> None:
        with self._conn() as conn:
            conn.execute(f"DELETE FROM {self.table} WHERE arxiv_id = %s", (arxiv_id,))  # noqa: E501
