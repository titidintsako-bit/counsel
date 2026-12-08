"""/v1/ask tests: the locator is trusted for nothing but its offsets.

Every test here uses a fake embedder and a fake model, so the suite stays
offline. The real model is exercised by `make ask`, not by pytest.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from counsel import db
from counsel.config import Config
from counsel.ask import (
    DEFAULT_TOP_K,
    MAX_CONTEXT_CHARS,
    MAX_QUOTE_CHARS,
    MIN_QUOTE_CHARS,
    ask,
    build_prompt,
    chunk_id,
    json_object,
    locate,
    splice,
    strip_reasoning,
)
from counsel.embed import embed_chunks
from counsel.ingest import ingest_document
from counsel.retrieve import MAX_PASSAGE_CHARS, MIN_COSINE, Hit

VOCAB = ("arrested", "detained", "silent", "practitioner", "right", "court")


def fake_embed(text: str) -> list[float]:
    lowered = text.lower()
    return [float(lowered.count(word)) for word in VOCAB]


STATUTE = """\
Chapter 1

Republic of South Africa

1. The Republic of South Africa is one, sovereign, democratic state.

Access to courts

2.   Everyone has the right to have any dispute decided in a fair public hearing.

Arrested, detained and accused persons

3.   (1)   Everyone who is arrested has the right to remain silent.
      (2)   Everyone who is detained has the right to consult a legal practitioner.
"""

META = {
    "doc_id": "test-statute",
    "title": "Test Statute",
    "citation": "Test Statute, 1996",
    "doc_type": "act",
    "year": 1996,
    "source_path": "corpus/text/test-statute.txt",
    "corpus_version": "v1",
    "licence_note": "test",
    "pages": None,
}


@pytest.fixture()
def corpus_path(tmp_path: Path) -> Path:
    path = tmp_path / "corpus.db"
    conn = db.init(path)
    ingest_document(conn, META, STATUTE,
                    sha256=hashlib.sha256(STATUTE.encode()).hexdigest())
    embed_chunks(conn, fake_embed)
    conn.close()
    return path


@pytest.fixture()
def conn(corpus_path: Path):
    conn = db.init(corpus_path)
    yield conn
    conn.close()


def answering(chunk_id: str, quote: str):
    """A fake model that returns one locator object."""

    def locator(prompt: str) -> str:
        return json.dumps({"chunk_id": chunk_id, "quote": quote})

    return locator


def test_a_verified_quote_is_spliced_from_the_stored_text(conn) -> None:
    phrase = "Everyone who is arrested has the right to remain silent."
    answer = ask(conn, "arrested and silent", fake_embed,
                 answering("test-statute:s3(1)", phrase))

    assert answer.status == "answered"
    assert answer.reason is None
    quote = answer.citations[0]
    assert quote.quote == phrase
    assert quote.verified == "verbatim"
    assert quote.citation == "Test Statute, 1996, s 3(1)"
    # The offsets address the document, not the passage.
    assert STATUTE[quote.char_start:quote.char_end] == phrase
    assert answer.answer.startswith("\u201c" + phrase)


def test_a_whitespace_difference_is_spliced_to_the_stored_bytes(conn) -> None:
    # The model copies something with a double space; the returned quote is the
    # exact stored slice, so the citation still indexes the source.
    answer = ask(conn, "arrested and silent", fake_embed,
                 answering("test-statute:s3(1)",
                           "Every one who is arrested  has the right to remain silent."
                           .replace("Every one", "Everyone")))

    assert answer.status == "answered"
    quote = answer.citations[0]
    assert quote.verified == "whitespace_only"
    # The stored slice keeps its whitespace; the display copy is for prose.
    assert STATUTE[quote.char_start:quote.char_end] == quote.quote
    assert quote.display == "Everyone who is arrested has the right to remain silent."
    assert answer.answer.startswith("\u201c" + quote.display)


def test_a_fabricated_quote_abstains(conn) -> None:
    answer = ask(conn, "arrested and silent", fake_embed,
                 answering("test-statute:s3(1)",
                           "Everyone who is arrested must be told the time of arrest."))

    assert answer.status == "abstain"
    assert answer.reason == "unverified"
    assert answer.answer.startswith("The quoted phrase is not in the retrieved text.")
    assert answer.citations == ()


def test_a_quote_below_the_minimum_length_abstains(conn) -> None:
    # "remain silent." is really in the statute and is 14 characters: long
    # enough to verify, too short to locate a passage. The window is enforced
    # by the server, not merely requested in the prompt.
    answer = ask(conn, "arrested and silent", fake_embed,
                 answering("test-statute:s3(1)", "remain silent."))

    assert answer.status == "abstain"
    assert answer.reason == "quote-too-short"
    assert answer.answer.startswith("The quoted phrase is too short")
    assert answer.citations == ()


@pytest.mark.parametrize("length", [MIN_QUOTE_CHARS - 1, MIN_QUOTE_CHARS])
def test_the_minimum_length_is_a_hard_boundary(conn, monkeypatch, length: int) -> None:
    import counsel.ask as ask_module

    text = "a" * length
    monkeypatch.setattr(ask_module, "search", lambda *a, **k: [_hit(1, text)])
    answer = ask(conn, "a question", None, answering("x:s1", text))

    if length < MIN_QUOTE_CHARS:
        assert answer.status == "abstain"
        assert answer.reason == "quote-too-short"
    else:
        assert answer.status == "answered"
        assert answer.citations[0].quote == text


@pytest.mark.parametrize("length", [MAX_QUOTE_CHARS, MAX_QUOTE_CHARS + 1])
def test_the_maximum_length_is_a_hard_boundary(conn, monkeypatch, length: int) -> None:
    # The cap is the 300 the prompt asks for, not a separate number.
    import counsel.ask as ask_module

    text = "a" * length
    monkeypatch.setattr(ask_module, "search", lambda *a, **k: [_hit(1, text)])
    answer = ask(conn, "a question", None, answering("x:s1", text))

    assert MAX_QUOTE_CHARS == 300
    if length > MAX_QUOTE_CHARS:
        assert answer.status == "abstain"
        assert answer.reason == "unverified"
    else:
        assert answer.status == "answered"
        assert len(answer.citations[0].quote) == MAX_QUOTE_CHARS


def test_the_prompt_brackets_around_a_chunk_id_are_ignored(conn) -> None:
    # The passage header is "[id] ...", so qwen3 hands the id back with its
    # brackets. That is the prompt's decoration, not a different passage.
    phrase = "Everyone who is arrested has the right to remain silent."
    answer = ask(conn, "arrested and silent", fake_embed,
                 answering("[test-statute:s3(1)]", phrase))

    assert answer.status == "answered"
    assert answer.citations[0].chunk_id == "test-statute:s3(1)"


def test_bracket_stripping_cannot_invent_a_locator() -> None:
    assert chunk_id("[test-statute:s3(1)]") == "test-statute:s3(1)"
    assert chunk_id("  'x:s1'  ") == "x:s1"
    assert chunk_id(None) is None
    assert chunk_id("[]") is None


def test_a_chunk_id_that_was_not_shown_abstains(conn) -> None:
    # A real phrase, but attributed to a section the model never saw.
    answer = ask(conn, "arrested and silent", fake_embed,
                 answering("test-statute:s99(1)",
                           "Everyone who is arrested has the right to remain silent."))

    assert answer.status == "abstain"
    assert answer.reason == "unknown-locator"


def test_a_model_that_declines_abstains(conn) -> None:
    answer = ask(conn, "arrested and silent", fake_embed,
                 answering(None, ""))  # type: ignore[arg-type]

    assert answer.status == "abstain"
    assert answer.reason == "model-abstained"


def test_empty_retrieval_abstains_without_calling_the_model(conn) -> None:
    called = False

    def locator(prompt: str) -> str:
        nonlocal called
        called = True
        return "{}"

    answer = ask(conn, "chocolate cake recipe", fake_embed, locator)

    assert answer.status == "abstain"
    assert answer.reason == "no-passages"
    assert answer.passages == ()
    assert called is False


def test_a_reply_that_is_not_json_abstains(conn) -> None:
    answer = ask(conn, "arrested and silent", fake_embed,
                 lambda prompt: "Section 3 looks relevant.")

    assert answer.status == "abstain"
    assert answer.reason == "unparseable"


def test_reasoning_before_the_answer_is_ignored() -> None:
    raw = ('Hmm, let me look. Example: {"chunk_id": "x", "quote": "no"}\n'
           "It is section 3.\n"
           '{"chunk_id": "test-statute:s3(1)", "quote": "remain silent"}')
    obj = json_object(strip_reasoning(raw))
    assert obj == {"chunk_id": "test-statute:s3(1)", "quote": "remain silent"}


def test_a_closed_thinking_block_is_cut() -> None:
    assert strip_reasoning('reasoning </think>{"chunk_id": null, "quote": ""}') == \
        '{"chunk_id": null, "quote": ""}'


def test_locate_tolerates_only_whitespace() -> None:
    source = "Everyone who is arrested\nhas the right to remain silent."
    span = locate(source, "is arrested has the right")
    assert span is not None
    start, end = span
    assert " ".join(source[start:end].split()) == "is arrested has the right"
    # Only whitespace may differ: changed words are not the source.
    assert locate(source, "is arrested has the duty") is None


def test_splice_returns_the_stored_span_not_the_model_string() -> None:
    source = "A detained person\nmay consult a legal practitioner."
    span = splice(source, "person may consult")
    assert span is not None
    start, end, verified = span
    assert source[start:end] == "person\nmay consult"
    assert verified == "whitespace_only"
    assert splice(source, "person must consult") is None


def _hit(n: int, text: str, cosine: float = 0.9) -> Hit:
    return Hit(chunk_id=f"x:s{n}", section=str(n), subsection=None, heading=None,
               citation="X, 1996", char_start=0, char_end=len(text), text=text,
               score=1.0, cosine=cosine, bm25=None)


def test_the_answer_path_passes_the_reranker_through(conn, monkeypatch) -> None:
    text = "Everyone who is arrested has the right to remain silent."
    seen: dict[str, object] = {}

    def fake_search(*args, **kwargs):
        seen.update(kwargs)
        return [_hit(1, text)]

    monkeypatch.setattr("counsel.ask.search", fake_search)
    rerank = lambda query, passages: [0.9 for _ in passages]  # noqa: E731
    answer = ask(conn, "arrested and silent", None, answering("x:s1", text),
                 rerank=rerank, min_rerank=0.5)

    assert answer.status == "answered"
    assert seen["rerank"] is rerank
    assert seen["min_rerank"] == 0.5


def test_an_abstain_carries_no_answer_state(conn, monkeypatch) -> None:
    monkeypatch.setattr("counsel.ask.search", lambda *a, **k: [])
    answer = ask(conn, "chocolate cake recipe", None, lambda prompt: "{}")

    assert answer.status == "abstain"
    assert answer.reason == "no-passages"
    assert "confidence" not in answer.as_dict()


def test_the_prompt_stays_inside_the_passage_budget() -> None:
    hits = [_hit(n, chr(96 + n) * MAX_PASSAGE_CHARS) for n in range(1, 6)]
    prompt, used = build_prompt("a question", hits)

    assert len(used) <= DEFAULT_TOP_K
    assert all(len(h.text) <= MAX_PASSAGE_CHARS for h in used)
    used_chars = sum(len(h.text) for h in used)
    assert used_chars <= MAX_CONTEXT_CHARS
    # Instructions plus question stay small; the total is the budget doc's target.
    assert len(prompt) < MAX_CONTEXT_CHARS + 900
    assert prompt.index("[x:s1]") < prompt.index("[x:s2]")


def test_the_answer_endpoint_serialises_a_verified_quote(corpus_path, monkeypatch) -> None:
    from counsel import server

    class FakeOllama:
        def __init__(self, cfg=None) -> None:
            pass

        def embed(self, text: str, model: str | None = None) -> list[float]:
            return fake_embed(text)

        def chat(self, messages, **kwargs) -> SimpleNamespace:
            return SimpleNamespace(content=json.dumps({
                "chunk_id": "test-statute:s3(2)",
                "quote": "Everyone who is detained has the right to consult a legal practitioner.",
            }))

    open_db = db.init  # server.db is this module: capture before patching
    monkeypatch.setattr(server, "Ollama", FakeOllama)
    # A fresh connection per request: SQLite objects belong to their thread, and
    # the endpoint runs in the threadpool.
    monkeypatch.setattr(server.db, "init", lambda path: open_db(corpus_path))

    # No reranker in a unit test: the ONNX session is ~1 GB and retrieval
    # ordering is covered by test_retrieve with a fake scorer.
    client = TestClient(server.create_app(replace(Config.load(), rerank=False)))
    resp = client.post("/v1/ask", json={"question": "detained legal practitioner"})

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "answered"
    assert body["citations"][0]["chunk_id"] == "test-statute:s3(2)"
    assert body["citations"][0]["verified"] == "verbatim"
    assert body["passages"]


def test_the_answer_endpoint_rejects_an_empty_question() -> None:
    from counsel import server

    client = TestClient(server.create_app())
    resp = client.post("/v1/ask", json={"question": "   "})
    assert resp.status_code == 400


def test_an_abstain_reports_the_candidate_the_floor_rejected(conn) -> None:
    # Shared vocabulary puts the best chunk at cosine ~0.41: above zero, below
    # MIN_COSINE. That is exactly the case a bare "no passage answers this"
    # cannot tell apart from a broken search, so the refusal names it.
    answer = ask(conn, "arrested detained", fake_embed, lambda prompt: "{}")

    assert answer.status == "abstain"
    assert answer.reason == "no-passages"
    assert answer.passages == ()
    assert answer.floor == pytest.approx(MIN_COSINE)
    assert answer.nearest is not None
    assert 0.0 < answer.nearest.cosine < MIN_COSINE
    assert answer.nearest.chunk_id in {"test-statute:s3(1)", "test-statute:s3(2)"}
    # Reported, never offered: the body stays the refusal itself.
    assert "nearest" not in answer.answer.lower()

    body = answer.as_dict()
    assert body["status"] == "abstain"
    assert body["floor"] == pytest.approx(MIN_COSINE)
    assert body["nearest"]["chunk_id"] == answer.nearest.chunk_id
    assert body["nearest"]["cosine"] == answer.nearest.cosine
    assert body["nearest"]["text"]


def test_an_answered_passage_carries_the_whole_stored_chunk(conn) -> None:
    phrase = "Everyone who is detained has the right to consult a legal practitioner."
    answer = ask(conn, "detained practitioner", fake_embed,
                 answering("test-statute:s3(2)", phrase))

    assert answer.status == "answered"
    passage = next(p for p in answer.passages if p.chunk_id == "test-statute:s3(2)")
    stored = conn.execute("SELECT text FROM chunks WHERE id = ?",
                          ("test-statute:s3(2)",)).fetchone()[0]

    assert passage.text in stored
    assert passage.chunk_text == stored

    body = answer.as_dict()
    shipped = next(p for p in body["passages"] if p["chunk_id"] == "test-statute:s3(2)")
    assert shipped["full_text"] == stored
    # An answer has nothing to explain, so the abstain fields stay empty.
    assert body["nearest"] is None


LONG_META = {
    "doc_id": "long-statute",
    "title": "Long Statute",
    "citation": "Long Statute, 1996",
    "doc_type": "act",
    "year": 1996,
    "source_path": "corpus/text/long-statute.txt",
    "corpus_version": "v1",
    "licence_note": "test",
    "pages": None,
}

LONG_CLAUSE = "Everyone who is detained has the right to consult a legal practitioner."


def test_a_clipped_passage_still_carries_the_whole_chunk(conn) -> None:
    # The prompt budget is why a passage is clipped to 450 characters; it is not
    # a reason to hide the rest of the subsection from whoever checks the quote.
    # Section 7 is only in this document, so the citation lookup finds this chunk
    # rather than one of the fixture's; the parser accepts a gap because a
    # consolidated act can lose a section to repeal.
    text = ("Chapter 1\n\nShort\n\n1.   The Republic is one, sovereign state.\n\n"
            "Long section\n\n7.   " + " ".join([LONG_CLAUSE] * 12))
    ingest_document(conn, LONG_META, text,
                    sha256=hashlib.sha256(text.encode()).hexdigest())
    embed_chunks(conn, fake_embed)

    answer = ask(conn, "section 7", fake_embed,
                 answering("long-statute:s7", LONG_CLAUSE))

    assert answer.status == "answered", answer.reason
    passage = next(p for p in answer.passages if p.chunk_id == "long-statute:s7")
    stored = conn.execute("SELECT text FROM chunks WHERE id = ?",
                          ("long-statute:s7",)).fetchone()[0]

    assert len(passage.text) <= MAX_PASSAGE_CHARS
    assert len(passage.text) < len(stored)  # clipped for the prompt
    assert passage.chunk_text == stored  # whole chunk for the reader
    assert passage.text in stored
    assert answer.citations[0].chunk_id == "long-statute:s7"
