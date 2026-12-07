"""Per-matter storage: encrypted SQLite, loaded only into memory.

A matter holds client material, so its database is never written to disk in
plaintext. The file on disk is a sealed envelope:

    magic (16 bytes) | scrypt salt (16) | AES-GCM nonce (12) | ciphertext

The key is derived from a passphrase with scrypt (n=2**14, r=8, p=1, 32 bytes)
and an independent random salt per matter. Opening a matter decrypts the image
into an in-memory SQLite database; closing it serialises that image, encrypts it
with a fresh nonce and atomically replaces the file. At no point does a plain
SQLite file exist under `matters/`.

There is no plaintext mode and no default key. A missing or wrong passphrase
raises `MatterLocked`; creating or opening a matter cannot silently produce an
unencrypted database.

The audit table lives inside the same encrypted database, so the record of who
opened a matter, what was ingested into it and which answers cited what is
protected exactly like the material it describes. Every open, ingest, ask and
audit read is written through `db.audit`.
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from . import db
from .embed import Embedder, embed_chunks
from .ingest import ingest_document, paragraph_chunks

MAGIC = b"COUNSELMATTER1\n"
SALT_LEN = 16
NONCE_LEN = 12
KEY_LEN = 32
# 2**14 * 8 * 1 blocks is 16 MiB, so maxmem must be above that.
SCRYPT_N = 2**14
SCRYPT_R = 8
SCRYPT_P = 1
SCRYPT_MAXMEM = 64 * 1024 * 1024

# A matter id is a directory name and a URL segment. It is not the client's
# name: titles live inside the encrypted database, so listing the directory
# reveals only opaque ids.
_ID_CHARS = frozenset("abcdefghijklmnopqrstuvwxyz0123456789-")

MAX_DOCUMENT_CHARS = 5_000_000

_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


class MatterError(RuntimeError):
    """Base class for matter storage errors."""


class MatterLocked(MatterError):
    """The matter cannot be decrypted: no passphrase, or the wrong one."""


class MatterNotFound(MatterError):
    """No matter with that id exists."""


class MatterExists(MatterError):
    """A matter with that id already exists."""


class MatterCorrupt(MatterError):
    """The stored envelope is not a Councel matter database."""


def _lock_for(path: Path) -> threading.Lock:
    key = str(path.resolve())
    with _LOCKS_GUARD:
        lock = _LOCKS.get(key)
        if lock is None:
            lock = _LOCKS[key] = threading.Lock()
        return lock


def _check_id(matter_id: str) -> str:
    if not matter_id or len(matter_id) > 64:
        raise ValueError("matter id must be 1-64 characters")
    if ".." in matter_id or any(ch not in _ID_CHARS for ch in matter_id):
        raise ValueError("matter id may contain only a-z, 0-9 and '-'")
    return matter_id


@lru_cache(maxsize=64)
def _derive_key(passphrase: str, salt: bytes) -> bytes:
    return hashlib.scrypt(
        passphrase.encode("utf-8"),
        salt=salt,
        n=SCRYPT_N,
        r=SCRYPT_R,
        p=SCRYPT_P,
        dklen=KEY_LEN,
        maxmem=SCRYPT_MAXMEM,
    )


def seal(plaintext: bytes, passphrase: str, salt: bytes | None = None) -> bytes:
    """Encrypt one SQLite image; the salt is returned inside the envelope."""
    salt = salt or os.urandom(SALT_LEN)
    nonce = os.urandom(NONCE_LEN)
    key = _derive_key(passphrase, salt)
    ciphertext = AESGCM(key).encrypt(nonce, plaintext, MAGIC)
    return MAGIC + salt + nonce + ciphertext


def unseal(blob: bytes, passphrase: str) -> tuple[bytes, bytes]:
    """Decrypt an envelope, returning `(sqlite_image, salt)`."""
    head = len(MAGIC) + SALT_LEN + NONCE_LEN
    if len(blob) < head or not blob.startswith(MAGIC):
        raise MatterCorrupt("not a Counsel matter database")
    salt = blob[len(MAGIC):len(MAGIC) + SALT_LEN]
    nonce = blob[len(MAGIC) + SALT_LEN:head]
    key = _derive_key(passphrase, salt)
    try:
        plaintext = AESGCM(key).decrypt(nonce, blob[head:], MAGIC)
    except InvalidTag as exc:
        raise MatterLocked("wrong matter passphrase") from exc
    return plaintext, salt


def _memory_conn(image: bytes | None = None) -> sqlite3.Connection:
    """A private in-memory database, schema-created when `image` is empty."""
    conn = sqlite3.connect(":memory:")
    if image:
        conn.deserialize(image)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    if not image:
        conn.executescript(db.SCHEMA)
        conn.execute(
            """CREATE TABLE IF NOT EXISTS matter (
                   id TEXT PRIMARY KEY,
                   title TEXT NOT NULL,
                   created_at TEXT NOT NULL
               )"""
        )
        conn.commit()
    return conn


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


@dataclass(frozen=True)
class MatterInfo:
    id: str
    title: str
    created_at: str
    documents: int = 0
    chunks: int = 0
    bytes: int = 0
    locked: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "created_at": self.created_at,
            "documents": self.documents,
            "chunks": self.chunks,
            "bytes": self.bytes,
            "locked": self.locked,
        }


@dataclass
class MatterSession:
    """One decrypted matter, valid for the life of the `with` block."""

    id: str
    conn: sqlite3.Connection
    info: MatterInfo


class MatterStore:
    def __init__(self, root: Path, passphrase: str | None = None) -> None:
        self.root = Path(root)
        self.passphrase = passphrase

    # -- paths ---------------------------------------------------------
    def path(self, matter_id: str) -> Path:
        return self.root / _check_id(matter_id) / "matter.db"

    def _passphrase(self, passphrase: str | None) -> str:
        value = passphrase if passphrase is not None else self.passphrase
        if not value:
            raise MatterLocked(
                "matter passphrase required: set COUNSEL_MATTER_PASSPHRASE "
                "or pass one explicitly"
            )
        return value

    # -- reading -------------------------------------------------------
    @staticmethod
    def _info(conn: sqlite3.Connection, matter_id: str, path: Path) -> MatterInfo:
        meta = conn.execute("SELECT title, created_at FROM matter WHERE id=?",
                            (matter_id,)).fetchone()
        if meta is None:
            raise MatterCorrupt(f"{matter_id}: matter metadata is missing")
        documents = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        return MatterInfo(
            id=matter_id,
            title=meta["title"],
            created_at=meta["created_at"],
            documents=documents,
            chunks=chunks,
            bytes=path.stat().st_size if path.exists() else 0,
        )

    def list(self, *, passphrase: str | None = None) -> list[MatterInfo]:
        """Every matter on disk, decrypted just far enough to read its title.

        One matter with a different passphrase is reported as `locked` rather
        than hiding the rest: a practitioner can see that it exists and that it
        is not readable with the current key.
        """
        secret = self._passphrase(passphrase)  # fail closed, even with no matters
        if not self.root.exists():
            return []
        out: list[MatterInfo] = []
        for child in sorted(self.root.iterdir()):
            if not child.is_dir() or child.name.startswith("."):
                continue
            path = child / "matter.db"
            if not path.exists():
                continue
            try:
                plaintext, _ = unseal(path.read_bytes(), secret)
            except MatterError:
                out.append(MatterInfo(id=child.name, title="", created_at="",
                                      bytes=path.stat().st_size, locked=True))
                continue
            conn = _memory_conn(plaintext)
            try:
                out.append(self._info(conn, child.name, path))
            except (sqlite3.Error, MatterError):
                out.append(MatterInfo(id=child.name, title="", created_at="",
                                      bytes=path.stat().st_size, locked=True))
            finally:
                conn.close()
        return out

    def documents(self, conn: sqlite3.Connection) -> list[dict[str, Any]]:
        rows = conn.execute(
            """SELECT id, title, citation, doc_type, sha256, ingested_at
               FROM documents ORDER BY rowid"""
        ).fetchall()
        return [dict(row) for row in rows]

    def audit(self, matter_id: str, *, limit: int = 100,
              passphrase: str | None = None) -> list[dict[str, Any]]:
        with self.open(matter_id, actor="local", passphrase=passphrase,
                       audit_open=False) as session:
            rows = session.conn.execute(
                """SELECT ts, actor, action, object_type, object_id, detail
                   FROM audit ORDER BY id DESC LIMIT ?""",
                (max(1, min(limit, 500)),),
            ).fetchall()
            return [dict(row) for row in rows]

    # -- writing -------------------------------------------------------
    def create(self, matter_id: str | None, title: str, *, actor: str = "local",
               passphrase: str | None = None) -> MatterInfo:
        title = title.strip()
        if not title:
            raise ValueError("matter title is required")
        pid = _check_id(matter_id) if matter_id else f"m-{uuid.uuid4().hex[:12]}"
        path = self.path(pid)
        secret = self._passphrase(passphrase)
        with _lock_for(path):
            if path.exists():
                raise MatterExists(f"matter {pid!r} already exists")
            path.parent.mkdir(parents=True, exist_ok=True)
            os.chmod(path.parent, 0o700)

            created = datetime.now(timezone.utc).isoformat(timespec="seconds")
            conn = _memory_conn()
            try:
                conn.execute("INSERT INTO matter (id, title, created_at) VALUES (?,?,?)",
                             (pid, title, created))
                db.audit(conn, actor, "matter.create", "matter", pid, {"title": title})
                _atomic_write(path, seal(conn.serialize(), secret))
                return self._info(conn, pid, path)
            finally:
                conn.close()

    @contextmanager
    def open(self, matter_id: str, *, actor: str = "local",
             passphrase: str | None = None, audit_open: bool = True
             ) -> Iterator[MatterSession]:
        """Decrypt, yield the live connection, then re-encrypt atomically."""
        if not self.root.exists():
            raise MatterNotFound(f"matter {matter_id!r} does not exist")
        pid = _check_id(matter_id)
        path = self.path(pid)
        if not path.exists():
            raise MatterNotFound(f"matter {matter_id!r} does not exist")
        secret = self._passphrase(passphrase)
        with _lock_for(path):
            plaintext, salt = unseal(path.read_bytes(), secret)
            conn = _memory_conn(plaintext)
            try:
                info = self._info(conn, pid, path)
                if audit_open:
                    db.audit(conn, actor, "matter.open", "matter", pid)
                try:
                    yield MatterSession(id=pid, conn=conn, info=info)
                except BaseException:
                    conn.rollback()
                    raise
                finally:
                    conn.commit()
                    try:
                        _atomic_write(path, seal(conn.serialize(), secret, salt))
                    finally:
                        conn.close()
            except Exception:
                conn.close()
                raise

    def ingest_text(self, matter_id: str, *, title: str, text: str,
                    doc_id: str | None = None, citation: str | None = None,
                    filename: str | None = None, embedder: Embedder | None = None,
                    actor: str = "local", passphrase: str | None = None
                    ) -> dict[str, Any]:
        """Chunk and encrypt one client document, with its embeddings."""
        if not text.strip():
            raise ValueError("document text is empty")
        if len(text) > MAX_DOCUMENT_CHARS:
            raise ValueError(f"document is larger than {MAX_DOCUMENT_CHARS} characters")
        sha256 = hashlib.sha256(text.encode("utf-8")).hexdigest()
        did = doc_id or f"doc-{sha256[:12]}"
        meta = {
            "doc_id": did,
            "title": title.strip() or filename or "Untitled document",
            "citation": citation or title.strip() or filename,
            "doc_type": "matter",
            "year": None,
            "source_path": None,
            "corpus_version": None,
            "licence_note": None,
            "pages": None,
        }
        with self.open(matter_id, actor=actor, passphrase=passphrase) as session:
            chunks = ingest_document(session.conn, meta, text, sha256=sha256,
                                     chunker=paragraph_chunks)
            if embedder is not None:
                try:
                    embed_chunks(session.conn, embedder)
                except BaseException:
                    # An unembedded document is not usable by semantic search and
                    # its id would block a retry, so remove it before failing.
                    session.conn.execute("DELETE FROM documents WHERE id=?", (did,))
                    session.conn.commit()
                    raise
            db.audit(
                session.conn,
                actor,
                "document.ingest",
                "document",
                did,
                {"title": meta["title"], "chunks": chunks, "sha256": sha256,
                 "filename": filename},
            )
            return {"id": did, "title": meta["title"], "chunks": chunks,
                    "sha256": sha256, "citation": meta["citation"]}
