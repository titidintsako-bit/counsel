"""Embedding pass: chunk text -> float32 vectors in SQLite.

This is derived data, not source: `make ingest` rebuilds `corpus.db` from the
committed text and drops every vector with it, so `make embed` runs afterwards.
Vectors are keyed by chunk id and stored with their dimension, so pointing a
different embedding model at an existing table fails loudly instead of silently
mixing two vector spaces.

The embedding call is injected (`embedder: Callable[[str], list[float]]`) so the
tests can run with no model at all.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from typing import Callable

import numpy as np

from . import db
from .config import Config
from .ollama import Ollama

Embedder = Callable[[str], list[float]]


def to_blob(vec: list[float] | np.ndarray) -> bytes:
    return np.asarray(vec, dtype=np.float32).tobytes()


def from_blob(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


def stored_dim(conn: sqlite3.Connection) -> int | None:
    row = conn.execute("SELECT dim FROM vectors LIMIT 1").fetchone()
    return int(row["dim"]) if row else None


def store_vector(conn: sqlite3.Connection, chunk_id: str, vec: list[float]) -> None:
    if not vec:
        raise ValueError(f"{chunk_id}: embedder returned an empty vector")
    conn.execute(
        "INSERT OR REPLACE INTO vectors (chunk_id, dim, vec) VALUES (?,?,?)",
        (chunk_id, len(vec), to_blob(vec)),
    )


def embed_chunks(conn: sqlite3.Connection, embedder: Embedder, *,
                 batch: int = 25, progress: Callable[[int, int], None] | None = None) -> int:
    """Embed every chunk that has no vector yet. Returns the number written."""
    rows = conn.execute(
        """SELECT c.id, c.text FROM chunks c
           WHERE NOT EXISTS (SELECT 1 FROM vectors v WHERE v.chunk_id = c.id)
           ORDER BY c.rowid"""
    ).fetchall()

    dim = stored_dim(conn)
    done = 0
    for row in rows:
        vec = embedder(row["text"])
        if dim is None:
            dim = len(vec)
        elif len(vec) != dim:
            raise ValueError(
                f"{row['id']}: embedder returned {len(vec)} dimensions, "
                f"the table holds {dim}; clear the vectors and re-embed"
            )
        store_vector(conn, row["id"], vec)
        done += 1
        if done % batch == 0:
            conn.commit()
        if progress:
            progress(done, len(rows))
    conn.commit()
    return done


def clear_vectors(conn: sqlite3.Connection) -> None:
    conn.execute("DELETE FROM vectors")
    conn.commit()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Embed corpus chunks into SQLite (local model)")
    ap.add_argument("--db", default=None, help="default: <root>/corpus/corpus.db")
    ap.add_argument("--model", default=None, help="default: config embed_model")
    ap.add_argument("--rebuild", action="store_true",
                    help="delete existing vectors first (required after a model change)")
    args = ap.parse_args(argv)

    cfg = Config.load()
    client = Ollama(cfg)
    conn = db.init(args.db or cfg.corpus_db)
    try:
        if args.rebuild:
            clear_vectors(conn)
        total = conn.execute("SELECT COUNT(*) FROM vectors").fetchone()[0]
        if total and stored_dim(conn) != len(client.embed("dimension probe", args.model)):
            print("vectors exist at a different dimension; rerun with --rebuild",
                  file=sys.stderr)
            return 1

        started = time.time()
        written = embed_chunks(
            conn,
            lambda text: client.embed(text, args.model),
            progress=lambda n, of: print(f"  embedded {n}/{of}", file=sys.stderr)
            if n == of or n % 100 == 0 else None,
        )
        dim = stored_dim(conn)
        print(f"embedded {written} chunks ({total} already present) at dim {dim} "
              f"in {time.time() - started:.1f}s")
        return 0
    finally:
        conn.close()


if __name__ == "__main__":
    sys.exit(main())
