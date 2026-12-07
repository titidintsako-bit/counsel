"""SQLite storage: one corpus database for public law, one database per matter.

Matter isolation is enforced here, in SQL, not in prompt text.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Iterable

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS documents (
  id TEXT PRIMARY KEY,
  doc_type TEXT NOT NULL,
  title TEXT NOT NULL,
  citation TEXT,
  court TEXT,
  year INTEGER,
  date_judgment TEXT,
  source_path TEXT,
  sha256 TEXT UNIQUE,
  pages INTEGER,
  corpus_version TEXT,
  licence_note TEXT,
  ingested_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS chunks (
  id TEXT PRIMARY KEY,
  document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  ordinal INTEGER NOT NULL,
  section TEXT,
  subsection TEXT,
  page INTEGER,
  char_start INTEGER NOT NULL,
  char_end INTEGER NOT NULL,
  heading_path TEXT,
  text TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(document_id, ordinal);
CREATE INDEX IF NOT EXISTS chunks_section ON chunks(section, subsection);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
  text, section, citation, content='', tokenize='unicode61'
);

CREATE TABLE IF NOT EXISTS vectors (
  chunk_id TEXT PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
  dim INTEGER NOT NULL,
  vec BLOB NOT NULL
);

CREATE TABLE IF NOT EXISTS claims (
  id TEXT PRIMARY KEY,
  document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  chunk_id TEXT,
  speaker TEXT,
  proposition TEXT NOT NULL,
  polarity TEXT,
  topic TEXT,
  date_asserted TEXT,
  event_date TEXT,
  char_start INTEGER,
  char_end INTEGER
);

CREATE TABLE IF NOT EXISTS contradictions (
  id TEXT PRIMARY KEY,
  claim_a TEXT NOT NULL REFERENCES claims(id) ON DELETE CASCADE,
  claim_b TEXT NOT NULL REFERENCES claims(id) ON DELETE CASCADE,
  relation TEXT NOT NULL,
  severity TEXT,
  explanation TEXT,
  reviewer_status TEXT DEFAULT 'unreviewed',
  confidence REAL
);

CREATE TABLE IF NOT EXISTS audit (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts TEXT DEFAULT CURRENT_TIMESTAMP,
  actor TEXT NOT NULL,
  action TEXT NOT NULL,
  object_type TEXT,
  object_id TEXT,
  detail TEXT
);
"""


def connect(path: Path | str, *, create: bool = True) -> sqlite3.Connection:
    path = Path(path)
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init(path: Path | str) -> sqlite3.Connection:
    conn = connect(path)
    conn.executescript(SCHEMA)
    conn.commit()
    return conn


def audit(conn: sqlite3.Connection, actor: str, action: str,
          object_type: str | None = None, object_id: str | None = None,
          detail: dict[str, Any] | None = None) -> None:
    conn.execute(
        "INSERT INTO audit (actor, action, object_type, object_id, detail) VALUES (?,?,?,?,?)",
        (actor, action, object_type, object_id, json.dumps(detail) if detail else None),
    )
    conn.commit()


def add_document(conn: sqlite3.Connection, **fields: Any) -> str:
    cols = ", ".join(fields)
    marks = ", ".join("?" for _ in fields)
    conn.execute(f"INSERT INTO documents ({cols}) VALUES ({marks})", tuple(fields.values()))
    return str(fields["id"])


CHUNK_FIELDS = (
    "id", "document_id", "ordinal", "section", "subsection", "page",
    "char_start", "char_end", "heading_path", "text",
)


def add_chunks(conn: sqlite3.Connection, rows: Iterable[dict[str, Any]]) -> int:
    """Insert chunks and keep the FTS index in sync.

    `chunks.id` is TEXT, so the FTS row is keyed by the implicit integer
    `chunks.rowid`; searches join on that, not on the id.
    """
    rows = list(rows)
    for r in rows:
        cur = conn.execute(
            """INSERT INTO chunks
               (id, document_id, ordinal, section, subsection, page,
                char_start, char_end, heading_path, text)
               VALUES (:id, :document_id, :ordinal, :section, :subsection, :page,
                       :char_start, :char_end, :heading_path, :text)""",
            {field: r[field] for field in CHUNK_FIELDS},
        )
        conn.execute(
            "INSERT INTO chunks_fts (rowid, text, section, citation) VALUES (?,?,?,?)",
            (cur.lastrowid, r["text"], r.get("section") or "", r.get("citation") or ""),
        )
    conn.commit()
    return len(rows)


def quote_chunk(conn: sqlite3.Connection, section: str,
                subsection: str | None = None,
                document_id: str | None = None) -> sqlite3.Row | None:
    """Citation fast path: exact section lookup, no model, no embedding.

    Section numbers are unique only within a document, so the lookup is scoped
    when the caller knows which instrument it means.
    """
    where = "section=?" + (" AND document_id=?" if document_id else "")
    scope = (section, document_id) if document_id else (section,)
    if subsection:
        row = conn.execute(
            f"SELECT * FROM chunks WHERE {where} AND subsection=? LIMIT 1",
            (*scope, subsection),
        ).fetchone()
        if row:
            return row
    return conn.execute(
        f"SELECT * FROM chunks WHERE {where} ORDER BY ordinal LIMIT 1", scope
    ).fetchone()
