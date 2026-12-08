"""Matter storage: encryption at rest, ingest, scoped asks and the audit trail.

Every test uses the same fake bag-of-words embedder and a fake model, so the
suite stays offline. The property under test is the wall between matters: a
passage from one client's database must never be available to another's ask,
and nothing client-owned may sit on disk in plaintext.
"""

from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from counsel import db, server
from counsel.ask import ask
from counsel.config import Config
from counsel.embed import embed_chunks
from counsel.ingest import ingest_document, paragraph_chunks
from counsel.matter import (
    MAGIC,
    MatterExists,
    MatterLocked,
    MatterNotFound,
    MatterStore,
    seal,
    unseal,
)

PASS = "correct horse battery staple"
VOCAB = (
    "escrow", "bluebird", "nightjar", "deposit", "lease", "terminate",
    "republic", "court", "arrested", "silent",
)


def fake_embed(text: str) -> list[float]:
    lowered = text.lower()
    return [float(lowered.count(word)) for word in VOCAB]


CORPUS_TEXT = """\
Chapter 1

Republic of South Africa

1. The Republic of South Africa is one, sovereign, democratic state.

Arrested persons

2. (1) Everyone who is arrested has the right to remain silent.
"""

CORPUS_META = {
    "doc_id": "public-law",
    "title": "Public Law",
    "citation": "Public Law, 1996",
    "doc_type": "act",
    "year": 1996,
    "source_path": None,
    "corpus_version": "v1",
    "licence_note": "test",
    "pages": None,
}

MATTER_A = """\
Escrow terms

Project Bluebird is the code name for the acquisition. The client may release \
the escrow deposit to the seller on 1 March 2027, provided the lease is signed.

The escrow agent must terminate the agreement if the deposit is not paid.
"""

MATTER_B = """\
Distribution agreement

Project Nightjar appoints the distributor for Gauteng. No escrow is held under \
this agreement, and the deposit is not refundable.
"""


@pytest.fixture()
def store(tmp_path: Path) -> MatterStore:
    return MatterStore(tmp_path / "matters", passphrase=PASS)


@pytest.fixture()
def corpus_path(tmp_path: Path) -> Path:
    path = tmp_path / "corpus.db"
    conn = db.init(path)
    ingest_document(conn, CORPUS_META, CORPUS_TEXT,
                    sha256=hashlib.sha256(CORPUS_TEXT.encode()).hexdigest())
    embed_chunks(conn, fake_embed)
    conn.close()
    return path


@pytest.fixture()
def corpus(corpus_path: Path):
    conn = db.init(corpus_path)
    yield conn
    conn.close()


@pytest.fixture()
def matter_a(store: MatterStore) -> str:
    store.create("alpha", "Alpha matter", passphrase=PASS)
    store.ingest_text("alpha", title="Escrow terms", text=MATTER_A,
                      doc_id="client-a", passphrase=PASS, embedder=fake_embed)
    return "alpha"


@pytest.fixture()
def matter_b(store: MatterStore) -> str:
    store.create("beta", "Beta matter", passphrase=PASS)
    store.ingest_text("beta", title="Distribution agreement", text=MATTER_B,
                      doc_id="client-b", passphrase=PASS, embedder=fake_embed)
    return "beta"


def answering(chunk: str, quote: str):
    def locator(prompt: str) -> str:
        return json.dumps({"chunk_id": chunk, "quote": quote})

    return locator


def test_a_matter_file_is_an_encrypted_envelope_not_a_database(store: MatterStore) -> None:
    store.create("alpha", "Alpha matter", passphrase=PASS)
    store.ingest_text("alpha", title="Escrow terms", text=MATTER_A,
                      doc_id="client-a", passphrase=PASS, embedder=fake_embed)

    path = store.path("alpha")
    raw = path.read_bytes()

    assert raw.startswith(MAGIC)
    assert not raw.startswith(b"SQLite format 3")
    # The distinctive client text must not appear anywhere in the bytes.
    assert b"Project Bluebird" not in raw
    assert b"escrow deposit to the seller" not in raw


def test_reopening_with_the_right_passphrase_restores_the_matter(store: MatterStore) -> None:
    store.create("alpha", "Alpha matter", passphrase=PASS)
    store.ingest_text("alpha", title="Escrow terms", text=MATTER_A,
                      doc_id="client-a", passphrase=PASS, embedder=fake_embed)

    with store.open("alpha", passphrase=PASS) as session:
        assert session.info.title == "Alpha matter"
        assert session.info.documents == 1
        assert session.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] >= 1


def test_the_wrong_passphrase_fails_closed(store: MatterStore) -> None:
    store.create("alpha", "Alpha matter", passphrase=PASS)

    with pytest.raises(MatterLocked):
        with store.open("alpha", passphrase="not the passphrase"):
            pass

    # A failed open must not damage the envelope.
    with store.open("alpha", passphrase=PASS) as session:
        assert session.info.title == "Alpha matter"


def test_no_passphrase_never_creates_a_matter(tmp_path: Path) -> None:
    locked = MatterStore(tmp_path / "matters")

    with pytest.raises(MatterLocked):
        locked.create("alpha", "Alpha matter")
    assert not (tmp_path / "matters" / "alpha" / "matter.db").exists()


def test_an_unknown_matter_is_not_found(store: MatterStore) -> None:
    with pytest.raises(MatterNotFound):
        with store.open("missing", passphrase=PASS):
            pass


def test_a_duplicate_matter_is_refused(store: MatterStore) -> None:
    store.create("alpha", "Alpha matter", passphrase=PASS)
    with pytest.raises(MatterExists):
        store.create("alpha", "Another title", passphrase=PASS)


def test_listing_reads_titles_and_marks_another_key_locked(store: MatterStore) -> None:
    store.create("alpha", "Alpha matter", passphrase=PASS)
    store.create("beta", "Beta matter", passphrase="a different passphrase")

    listed = {info.id: info for info in store.list()}

    assert listed["alpha"].title == "Alpha matter"
    assert listed["alpha"].locked is False
    assert listed["beta"].locked is True
    assert listed["beta"].title == ""


def test_paragraph_chunks_are_exact_and_positional() -> None:
    text = "First paragraph.\n\nSecond paragraph.\n\n" + ("word " * 800)
    chunks = paragraph_chunks("doc", text)

    assert [chunk.id for chunk in chunks] == [f"doc:p{i}" for i in range(1, len(chunks) + 1)]
    for chunk in chunks:
        assert text[chunk.char_start:chunk.char_end] == chunk.text
        assert chunk.section is None
    assert all(len(chunk.text) <= 2400 for chunk in chunks)


def test_a_matter_ask_answers_from_the_matter_with_provenance(
    corpus, store: MatterStore, matter_a: str
) -> None:
    phrase = "The client may release the escrow deposit to the seller on 1 March 2027"

    with store.open("alpha", passphrase=PASS) as session:
        answer = ask(corpus, "bluebird escrow deposit", fake_embed,
                     answering("client-a:p1", phrase), matter=session.conn)

    assert answer.status == "answered"
    citation = answer.citations[0]
    assert citation.chunk_id == "client-a:p1"
    assert citation.source == "matter"
    assert citation.citation == "Escrow terms"
    assert answer.passages[0].source == "matter"
    assert MATTER_A[citation.char_start:citation.char_end] == citation.quote


def test_matter_a_cannot_cite_matter_b(
    corpus, store: MatterStore, matter_a: str, matter_b: str
) -> None:
    with store.open("alpha", passphrase=PASS) as session:
        # The model names a chunk that exists only in the other client's file.
        answer = ask(corpus, "bluebird escrow deposit", fake_embed,
                     answering("client-b:p1",
                               "Project Nightjar appoints the distributor for Gauteng"),
                     matter=session.conn)

    assert answer.status == "abstain"
    assert answer.reason == "unknown-locator"
    assert all(hit.chunk_id != "client-b:p1" for hit in answer.passages)
    assert all(hit.source in {"corpus", "matter"} for hit in answer.passages)


def test_a_question_only_matter_b_answers_returns_nothing_in_matter_a(
    corpus, store: MatterStore, matter_a: str, matter_b: str
) -> None:
    with store.open("alpha", passphrase=PASS) as session:
        answer = ask(corpus, "nightjar distributor gauteng", fake_embed,
                     answering("client-b:p1", "no"), matter=session.conn)

    assert answer.status == "abstain"
    assert answer.reason == "no-passages"
    assert answer.passages == ()


def test_ingest_and_open_write_audit_rows(store: MatterStore, matter_a: str) -> None:
    rows = store.audit("alpha", passphrase=PASS)
    actions = [row["action"] for row in rows]

    assert "matter.create" in actions
    assert "matter.open" in actions
    assert "document.ingest" in actions
    ingest = next(row for row in rows if row["action"] == "document.ingest")
    assert ingest["object_id"] == "client-a"
    assert json.loads(ingest["detail"])["chunks"] >= 1


def test_seal_and_unseal_round_trip() -> None:
    blob = seal(b"plain", PASS)
    plain, salt = unseal(blob, PASS)
    assert plain == b"plain"
    assert len(salt) == 16
    assert blob != seal(b"plain", PASS)  # fresh salt and nonce each time


def test_a_tampered_envelope_is_not_silently_accepted(store: MatterStore) -> None:
    store.create("alpha", "Alpha matter", passphrase=PASS)
    path = store.path("alpha")
    raw = bytearray(path.read_bytes())
    raw[-1] ^= 0xFF
    path.write_bytes(bytes(raw))

    with pytest.raises(MatterLocked):
        with store.open("alpha", passphrase=PASS):
            pass


# -- the HTTP surface -------------------------------------------------


class FakeOllama:
    locator: dict[str, str] = {}

    def __init__(self, cfg=None) -> None:
        pass

    def embed(self, text: str, model: str | None = None) -> list[float]:
        return fake_embed(text)

    def chat(self, messages, **kwargs) -> SimpleNamespace:
        return SimpleNamespace(content=json.dumps(self.locator))


@pytest.fixture()
def client(tmp_path: Path, corpus_path: Path, monkeypatch) -> TestClient:
    import counsel.ask as ask_module

    open_db = db.init  # capture before patching server.db.init
    monkeypatch.setattr(server, "Ollama", FakeOllama)
    monkeypatch.setattr(server.db, "init", lambda path: open_db(corpus_path))
    # Retrieval is covered above with the fake embedder; the endpoint under
    # test is storage, scoping and audit, not ranking.
    monkeypatch.setattr(ask_module, "retrieve_sources", ask_module.retrieve_sources)
    # The server constructs its own Ollama, so the fixed reply lives on the class.
    FakeOllama.locator = {
        "chunk_id": "client-a:p1",
        "quote": "The client may release the escrow deposit to the seller on 1 March 2027",
    }
    cfg = replace(Config.load(), root=tmp_path, rerank=False, matter_passphrase=PASS)
    return TestClient(server.create_app(cfg))


def test_the_http_surface_creates_ingests_and_answers(client: TestClient) -> None:
    created = client.post("/v1/matters", json={"id": "alpha", "title": "Alpha matter"})
    assert created.status_code == 201
    assert created.json()["matter"]["id"] == "alpha"

    ingested = client.post(
        "/v1/matters/alpha/documents",
        json={"title": "Escrow terms", "text": MATTER_A, "doc_id": "client-a"},
    )
    assert ingested.status_code == 201
    assert ingested.json()["document"]["chunks"] >= 1

    answered = client.post(
        "/v1/ask", json={"question": "bluebird escrow deposit", "matter_id": "alpha"}
    )
    assert answered.status_code == 200
    body = answered.json()
    assert body["status"] == "answered"
    assert body["matter_id"] == "alpha"
    assert body["citations"][0]["source"] == "matter"

    audit = client.get("/v1/matters/alpha/audit").json()["audit"]
    actions = [row["action"] for row in audit]
    assert "matter.create" in actions
    assert "document.ingest" in actions
    assert "ask" in actions
    ask_row = next(row for row in audit if row["action"] == "ask")
    assert json.loads(ask_row["detail"])["chunk_ids"] == ["client-a:p1"]


def test_the_http_surface_lists_matters_with_a_per_request_passphrase(
    client: TestClient,
) -> None:
    created = client.post(
        "/v1/matters",
        json={"id": "alpha", "title": "Alpha matter", "passphrase": PASS},
    )
    assert created.status_code == 201

    listed = client.post("/v1/matters/list", json={"passphrase": PASS})
    assert listed.status_code == 200
    assert [(m["id"], m["title"], m["locked"]) for m in listed.json()["matters"]] == [
        ("alpha", "Alpha matter", False)
    ]

    # The wrong phrase must not hide the matter, only mark it unreadable.
    locked = client.post("/v1/matters/list", json={"passphrase": "wrong phrase"})
    assert locked.status_code == 200
    assert locked.json()["matters"][0]["locked"] is True
    assert locked.json()["matters"][0]["title"] == ""


def test_a_pdf_document_is_extracted_without_a_plaintext_file(
    client: TestClient, tmp_path: Path, monkeypatch
) -> None:
    def fake_pdf(data, *, corpus_cleanup):
        assert corpus_cleanup is False
        return MATTER_A if data.startswith(b"%PDF") else ""

    monkeypatch.setattr(server, "pdf_bytes_to_text", fake_pdf)
    assert client.post("/v1/matters",
                       json={"id": "alpha", "title": "Alpha matter"}).status_code == 201

    ingested = client.post(
        "/v1/matters/alpha/documents",
        json={
            "filename": "lease.pdf",
            "pdf": base64.b64encode(b"%PDF-1.4\n...").decode(),
        },
    )

    assert ingested.status_code == 201
    # The title is what a quote is cited to, so it reads as a document name
    # rather than as the file it arrived in.
    assert ingested.json()["document"]["title"] == "lease"
    assert ingested.json()["document"]["chunks"] >= 1
    envelope = (tmp_path / "matters" / "alpha" / "matter.db").read_bytes()
    assert b"Project Bluebird" not in envelope
    assert list((tmp_path / "matters").rglob("*.txt")) == []


def test_a_document_title_drops_only_the_pdf_extension() -> None:
    assert server.document_title("Lease, 12 June 2026.pdf") == "Lease, 12 June 2026"
    assert server.document_title("LEASE.PDF") == "LEASE"
    assert server.document_title("  notice of motion  ") == "notice of motion"
    assert server.document_title("draft.pdf.txt") == "draft.pdf.txt"
    assert server.document_title(None) == ""


def test_invalid_pdf_base64_is_a_client_error(client: TestClient) -> None:
    assert client.post("/v1/matters",
                       json={"id": "alpha", "title": "Alpha matter"}).status_code == 201

    refused = client.post(
        "/v1/matters/alpha/documents",
        json={"filename": "lease.pdf", "pdf": "not base64!"},
    )
    assert refused.status_code == 400


def test_the_http_surface_does_not_leak_across_matters(client: TestClient) -> None:
    for matter_id, title, text, doc in (
        ("alpha", "Alpha matter", MATTER_A, "client-a"),
        ("beta", "Beta matter", MATTER_B, "client-b"),
    ):
        assert client.post("/v1/matters",
                           json={"id": matter_id, "title": title}).status_code == 201
        assert client.post(
            f"/v1/matters/{matter_id}/documents",
            json={"title": title, "text": text, "doc_id": doc},
        ).status_code == 201

    # The fixed model names client-b's chunk; scoped to alpha it was not shown.
    FakeOllama.locator = {
        "chunk_id": "client-b:p1",
        "quote": "Project Nightjar appoints the distributor for Gauteng",
    }
    answer = client.post(
        "/v1/ask", json={"question": "bluebird escrow deposit", "matter_id": "alpha"}
    ).json()

    assert answer["status"] == "abstain"
    assert answer["reason"] == "unknown-locator"
    assert all(p["chunk_id"] != "client-b:p1" for p in answer["passages"])


def test_an_unknown_matter_is_404(client: TestClient) -> None:
    resp = client.post("/v1/ask", json={"question": "anything", "matter_id": "nope"})
    assert resp.status_code == 404


def test_matter_routes_fail_closed_without_a_passphrase(tmp_path: Path) -> None:
    cfg = replace(Config.load(), root=tmp_path, rerank=False, matter_passphrase=None)
    locked = TestClient(server.create_app(cfg))

    assert locked.post("/v1/matters", json={"title": "x"}).status_code == 423
    assert locked.post("/v1/matters/list", json={}).status_code == 423
