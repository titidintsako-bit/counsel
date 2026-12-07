"""Retrieval tests: the embedding pass, hybrid fusion, the abstain floor, clipping.

Every test here uses a fake embedder, so the suite stays offline and fast. The
real model is exercised by `make embed` and `make search`, not by pytest.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from counsel import db
from counsel.embed import embed_chunks, from_blob, stored_dim
from counsel.ingest import chunk_text, ingest_document
from counsel.quote import verify_quote
from counsel.retrieve import (
    MIN_COSINE,
    Hit,
    _reranked,
    fts_match,
    passage,
    rerank_text,
    search,
    section_reference,
    terms,
)

ROOT = Path(__file__).resolve().parents[2]
CORPUS_TEXT = ROOT / "corpus" / "text" / "sa-constitution-1996.txt"

VOCAB = (
    "arrested", "detained", "silent", "practitioner", "republic", "supreme",
    "law", "courts", "hearing", "chocolate", "cake", "recipe",
)


def fake_embed(text: str) -> list[float]:
    """A deterministic bag-of-words vector over a tiny vocabulary."""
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

REG_TEXT = """\
Scope

1. This regulation applies to arrested persons.

Detained persons

3. (1) A detained person must be brought before a court.
   (2) A detained person may consult a legal practitioner.
"""

REG_META = {
    "doc_id": "test-regulation",
    "title": "Test Regulation",
    "citation": "Test Regulation, 2020",
    "doc_type": "regulation",
    "year": 2020,
    "source_path": "corpus/text/test-regulation.txt",
    "corpus_version": "v1",
    "licence_note": "test",
    "pages": None,
}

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
def conn(tmp_path: Path):
    conn = db.init(tmp_path / "corpus.db")
    ingest_document(conn, META, STATUTE,
                    sha256=hashlib.sha256(STATUTE.encode()).hexdigest())
    yield conn
    conn.close()


def test_embed_pass_writes_one_float32_vector_per_chunk(conn) -> None:
    written = embed_chunks(conn, fake_embed)
    chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    assert written == chunks
    assert conn.execute("SELECT COUNT(*) FROM vectors").fetchone()[0] == chunks

    row = conn.execute("SELECT dim, vec FROM vectors LIMIT 1").fetchone()
    assert row["dim"] == len(VOCAB)
    assert from_blob(row["vec"]).dtype == np.float32
    assert from_blob(row["vec"]).shape == (len(VOCAB),)


def test_embedding_again_is_a_no_op(conn) -> None:
    embed_chunks(conn, fake_embed)
    assert embed_chunks(conn, fake_embed) == 0


def test_a_changed_embedding_dimension_is_refused(conn) -> None:
    embed_chunks(conn, fake_embed)
    # Leave one chunk pending so the mismatched embedder is actually called.
    conn.execute("DELETE FROM vectors WHERE chunk_id = (SELECT chunk_id FROM vectors LIMIT 1)")
    conn.commit()
    with pytest.raises(ValueError, match="dimensions"):
        embed_chunks(conn, lambda text: [1.0, 0.0], batch=1)


def test_hybrid_search_finds_the_arrest_subsection(conn) -> None:
    embed_chunks(conn, fake_embed)
    hits = search(conn, "arrested and silent", fake_embed, top_k=3)
    assert hits
    assert hits[0].chunk_id.endswith("s3(1)")
    assert "remain silent" in hits[0].text
    assert hits[0].cosine >= MIN_COSINE
    assert hits[0].bm25 is not None


def test_an_off_topic_question_returns_nothing(conn) -> None:
    embed_chunks(conn, fake_embed)
    assert search(conn, "chocolate cake recipe", fake_embed) == []


def test_the_cosine_floor_can_refuse_a_term_match(conn) -> None:
    embed_chunks(conn, fake_embed)
    # "detained" occurs, so BM25 would rank it; a floor above every cosine
    # still leaves the FTS side, so the gate is tested on meaning alone by
    # removing the words from the query.
    assert search(conn, "held in custody", fake_embed, min_cosine=1.01) == []


def test_the_floor_applies_to_a_bm25_only_match(conn) -> None:
    # "sovereign" is in the text but not in the fake vocabulary, so every cosine
    # is 0: the only evidence is the word match. A word match alone must not
    # clear the floor, or an off-topic question with one shared noun answers.
    embed_chunks(conn, fake_embed)
    assert search(conn, "sovereign", fake_embed) == []
    # Without an embedder there is nothing to gate on, so FTS still works.
    assert search(conn, "sovereign", None)


def test_search_without_embeddings_still_uses_fts(conn) -> None:
    hits = search(conn, "legal practitioner", None)
    assert [hit.chunk_id for hit in hits][:1] == ["test-statute:s3(2)"]
    assert hits[0].cosine == 0.0


def test_a_bare_section_reference_retrieves_that_section(conn) -> None:
    # "section" and "rights" occur everywhere in a statute; only the citation
    # itself makes s 3 the answer, so it must come from the section lookup.
    hits = search(conn, "section 3", None, top_k=3)
    assert [hit.chunk_id for hit in hits][:2] == ["test-statute:s3(1)",
                                                  "test-statute:s3(2)"]


def test_a_subsection_reference_is_shown_first(conn) -> None:
    hits = search(conn, "s 3(2)", None, top_k=2)
    assert hits[0].chunk_id == "test-statute:s3(2)"


def test_a_section_the_corpus_does_not_hold_is_not_invented(conn) -> None:
    assert search(conn, "s 99", None) == []


def _candidates() -> list[Hit]:
    return [
        Hit(chunk_id="d:s1", section="1", subsection=None, heading=None,
            citation="D", char_start=0, char_end=6, text="alpha alpha",
            score=0.03, cosine=0.7, bm25=None),
        Hit(chunk_id="d:s2", section="2", subsection=None, heading=None,
            citation="D", char_start=7, char_end=19, text="beta gamma",
            score=0.02, cosine=0.7, bm25=None),
    ]


def test_the_reranker_decides_the_order_and_can_drop_candidates() -> None:
    # The reranker scores the pair, so it can prefer a passage fusion ranked
    # lower; with min_rerank it can also refuse everything.
    hits = _candidates()
    # Default policy: filter, keep fusion order (the reranker's ordering was
    # measured worse than fusion's).
    gated = _reranked(lambda q, ps: [0.1, 0.9], "q", hits, top_k=2, min_rerank=0.5)
    assert [h.chunk_id for h in gated] == ["d:s2"]
    assert gated[0].rerank == 0.9

    # On request it can reorder instead.
    ordered = _reranked(lambda q, ps: [0.1, 0.9], "q", hits, top_k=2,
                        min_rerank=None, order=True)
    assert [h.chunk_id for h in ordered] == ["d:s2", "d:s1"]

    dropped = _reranked(lambda q, ps: [0.0, 0.0], "q", hits, top_k=2, min_rerank=0.5)
    assert dropped == []


def test_the_cross_encoder_sees_the_heading_not_the_citation() -> None:
    hit = _candidates()[0]
    hit = Hit(chunk_id=hit.chunk_id, section=hit.section, subsection=hit.subsection,
              heading="Human dignity", citation="Constitution, 1996",
              char_start=0, char_end=len(hit.text), text=hit.text,
              score=1.0, cosine=0.8, bm25=None)
    assert rerank_text(hit) == "Human dignity: alpha alpha"


def test_a_reranker_that_returns_the_wrong_count_is_an_error() -> None:
    with pytest.raises(ValueError, match="scores for"):
        _reranked(lambda q, ps: [0.5], "q", _candidates(), top_k=2, min_rerank=None)


def test_search_hands_its_candidates_to_the_reranker(conn) -> None:
    embed_chunks(conn, fake_embed)
    seen: dict[str, object] = {}

    def scorer(query: str, passages: list[str]) -> list[float]:
        seen["query"] = query
        seen["count"] = len(passages)
        return [0.5 for _ in passages]

    hits = search(conn, "arrested and silent", fake_embed, top_k=2, rerank=scorer)
    assert hits and all(h.rerank == 0.5 for h in hits)
    assert seen["query"] == "arrested and silent"
    assert seen["count"] == len(hits)


def test_a_section_number_in_two_documents_is_not_interleaved(conn) -> None:
    # s 3 of the statute is not s 3 of the regulation. With both ingested the
    # citation lookup must keep each document's chunks together, in ingestion
    # order, rather than mixing them by ordinal.
    ingest_document(conn, REG_META, REG_TEXT,
                    sha256=hashlib.sha256(REG_TEXT.encode()).hexdigest())
    hits = search(conn, "section 3", None, top_k=4)
    assert [h.chunk_id for h in hits] == [
        "test-statute:s3(1)", "test-statute:s3(2)",
        "test-regulation:s3(1)", "test-regulation:s3(2)",
    ]


def test_a_named_instrument_scopes_the_citation_lookup(conn) -> None:
    ingest_document(conn, REG_META, REG_TEXT,
                    sha256=hashlib.sha256(REG_TEXT.encode()).hexdigest())
    hits = search(conn, "section 3 of the Test Regulation", None, top_k=4)
    assert {h.chunk_id.split(":")[0] for h in hits} == {"test-regulation"}


def test_document_id_scopes_the_ranked_path_too(conn) -> None:
    ingest_document(conn, REG_META, REG_TEXT,
                    sha256=hashlib.sha256(REG_TEXT.encode()).hexdigest())
    hits = search(conn, "detained legal practitioner", None, top_k=4,
                  document_id="test-regulation")
    assert hits
    assert all(h.chunk_id.startswith("test-regulation:") for h in hits)


def test_quote_chunk_is_scoped_to_a_document(conn) -> None:
    ingest_document(conn, REG_META, REG_TEXT,
                    sha256=hashlib.sha256(REG_TEXT.encode()).hexdigest())
    row = db.quote_chunk(conn, "3", document_id="test-regulation")
    assert row is not None and row["document_id"] == "test-regulation"


def test_a_bare_section_reference_does_not_embed(conn) -> None:
    def refuse(text: str) -> list[float]:
        raise AssertionError("a citation lookup must not embed")

    hits = search(conn, "section 3", refuse, top_k=2)
    assert hits[0].chunk_id == "test-statute:s3(1)"
    assert hits[0].cosine == 0.0


def test_section_reference_reads_the_citation_not_the_word() -> None:
    ref = section_reference("What does section 35(2) say?")
    assert ref is not None
    assert (ref.section, ref.subsection) == ("35", "2")
    assert section_reference("s 76(1)") is not None
    assert section_reference("s35").section == "35"  # type: ignore[union-attr]
    assert section_reference("what's 35 in binary") is None
    assert section_reference("what rights do detained people have") is None


def test_terms_and_match_drop_stopwords_and_quote_input() -> None:
    assert terms("What are the rights of a detained person?") == [
        "rights", "detained", "person",
    ]
    assert fts_match(["detained", "rights"]) == '"detained" OR "rights"'
    assert fts_match([]) is None


def test_short_text_is_its_own_passage() -> None:
    text = "Everyone who is arrested has the right to remain silent."
    assert passage(text, ["arrested"]) == (0, len(text))


def test_a_clean_line_start_is_preferred_to_a_wrapped_fragment() -> None:
    # Both windows mention one query term; the second starts at a paragraph
    # boundary, so it is the readable choice.
    text = (
        "rity of the person and the body\n" + "filler text about boundaries\n" * 20
        + "\nDetained persons have the right to remain silent.\n"
    )
    start, _ = passage(text, ["detained"], max_chars=120)
    assert text[start:].startswith("Detained persons") or "Detained persons" in text[start:start + 60]


def test_long_text_is_clipped_to_the_relevant_window() -> None:
    filler = "Schedule item about municipal boundaries and ward delimitation.\n"
    target = "A detained person must be brought before a court within 48 hours.\n"
    text = filler * 30 + target + filler * 30
    start, end = passage(text, ["detained", "court"], max_chars=400)
    assert end - start <= 400
    assert "within 48 hours" in text[start:end]
    # The window is a real slice, not a reconstruction.
    assert text[start:end].strip() == text[start:end]


@pytest.mark.skipif(not CORPUS_TEXT.exists(), reason="corpus text not extracted yet")
def test_oversized_s76_is_clipped_but_stays_byte_exact() -> None:
    text = CORPUS_TEXT.read_text(encoding="utf-8")
    chunk = next(c for c in chunk_text("sa-constitution-1996", text)
                 if c.id == "sa-constitution-1996:s76(1)")
    assert len(chunk.text) > 2000  # the reason clipping exists

    start, end = passage(chunk.text, ["province", "municipality"], max_chars=700)
    clipped = chunk.text[start:end]
    assert 0 < len(clipped) <= 700
    assert clipped == chunk.text[start:end]
    # And the clipped passage is still an exact slice of the source document.
    assert text[chunk.char_start + start:chunk.char_start + end] == clipped
    assert verify_quote(text, clipped).ok
