"""Ingestion tests: the structure parser, and the byte-exactness of every chunk."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from counsel import db
from counsel.extract import clean_layout_text
from counsel.ingest import chunk_text, ingest_document, iter_sections
from counsel.quote import slice_offsets, verify_quote

ROOT = Path(__file__).resolve().parents[2]
CORPUS_TEXT = ROOT / "corpus" / "text" / "sa-constitution-1996.txt"

STATUTE = """\
Chapter 1

Republic of South Africa

1. The Republic of South Africa is one, sovereign, democratic state founded on the
following values:
(a) human dignity;
(b) equality; and
(c) the rule of law.

Application

2. This Constitution is the supreme law of the Republic.

Access to courts

3.   Everyone has the right to have any dispute decided in a fair public hearing.

Arrested, detained and accused persons

4.   (1)   Everyone who is arrested has the right—
            (a) to remain silent; and
            (b) to be informed promptly.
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


def _assert_exact(text: str, chunks) -> None:
    for chunk in chunks:
        assert slice_offsets(text, chunk.char_start, chunk.char_end) == chunk.text
        assert verify_quote(text, chunk.text).ok


def test_every_chunk_slices_back_to_itself() -> None:
    chunks = chunk_text("test-statute", STATUTE)
    assert chunks
    _assert_exact(STATUTE, chunks)


def test_subsections_are_separate_chunks() -> None:
    chunks = chunk_text("test-statute", STATUTE)
    ids = [c.id for c in chunks]
    assert "test-statute:s4(1)" in ids
    assert "test-statute:s4(2)" in ids
    first = next(c for c in chunks if c.id == "test-statute:s4(1)")
    assert first.text.startswith("(1)   Everyone who is arrested")
    # Items (a) and (b) belong to subsection (1), not to chunks of their own.
    assert "(a) to remain silent" in first.text
    assert "to consult a legal practitioner" not in first.text
    assert first.section == 4 and first.subsection == "1"


def test_section_without_subsections_is_one_chunk() -> None:
    chunks = chunk_text("test-statute", STATUTE)
    section_3 = [c for c in chunks if c.section == 3]
    assert len(section_3) == 1
    assert section_3[0].subsection is None
    assert section_3[0].text.startswith("Everyone has the right")


def test_section_title_comes_from_the_line_above() -> None:
    titles = {s.number: s.title for s in iter_sections(STATUTE)}
    assert titles[4] == "Arrested, detained and accused persons"
    assert titles[3] == "Access to courts"
    assert titles[1] == "Republic of South Africa"
    # A chapter heading is furniture, not a section title.
    plain = "Chapter 1\n\n1. Body of section one.\n"
    assert next(iter(iter_sections(plain))).title is None


def test_out_of_order_and_far_numbers_are_not_sections() -> None:
    text = (
        "One\n\n1. First section body.\n\n"
        "Five\n\n5. Fifth section body.\n\n"
        "Three\n\n3. Numbering does not go backwards.\n\n"
        "Year\n\n2002. An amendment year is not a section.\n"
    )
    # A small forward gap is allowed (a repealed section), a backward or
    # absurdly distant number is not.
    assert [s.number for s in iter_sections(text)] == [1, 5]


def test_chunk_ids_are_unique() -> None:
    chunks = chunk_text("test-statute", STATUTE)
    assert len({c.id for c in chunks}) == len(chunks)


def test_chunks_do_not_overlap() -> None:
    chunks = chunk_text("test-statute", STATUTE)
    ordered = sorted(chunks, key=lambda c: c.char_start)
    for before, after in zip(ordered, ordered[1:]):
        assert before.char_end <= after.char_start


def test_schedule_items_after_the_last_section_are_excluded() -> None:
    text = (
        "Alpha\n\n1. Section one body.\n\n2. Section two body.\n\n"
        "SCHEDULE 1\n\n1. A schedule item that is not section three.\n"
    )
    chunks = chunk_text("test-statute", text)
    assert [c.section for c in chunks] == [1, 2]
    assert not any("schedule item" in c.text for c in chunks)


def test_ingest_writes_document_chunks_and_fts(tmp_path: Path) -> None:
    conn = db.init(tmp_path / "corpus.db")
    sha = hashlib.sha256(STATUTE.encode()).hexdigest()
    count = ingest_document(conn, META, STATUTE, sha256=sha)

    assert count == len(chunk_text("test-statute", STATUTE))
    document = conn.execute("SELECT * FROM documents WHERE id='test-statute'").fetchone()
    assert document["sha256"] == sha
    assert document["citation"] == "Test Statute, 1996"

    hit = conn.execute(
        """SELECT c.id, c.section FROM chunks_fts f JOIN chunks c ON c.rowid = f.rowid
           WHERE chunks_fts MATCH 'silent'"""
    ).fetchall()
    assert [row["id"] for row in hit] == ["test-statute:s4(1)"]
    conn.close()


def test_ingesting_the_same_document_twice_is_refused(tmp_path: Path) -> None:
    conn = db.init(tmp_path / "corpus.db")
    sha = hashlib.sha256(STATUTE.encode()).hexdigest()
    ingest_document(conn, META, STATUTE, sha256=sha)
    with pytest.raises(ValueError, match="already ingested"):
        ingest_document(conn, META, STATUTE, sha256=sha)
    conn.close()


def test_cleanup_drops_page_furniture_only() -> None:
    raw = (
        "Chapter 1: Founding Provisions\n"
        "\n"
        "Republic of South Africa\n"
        "\n"
        "1.    The Republic is one, sovereign state.\n"
        "      (a) human dignity;\n"
        "12\n"
        "\f"
        "Chapter 1: Founding Provisions\n"
        "\n"
        "2.    This Constitution is the supreme law.\n"
        "      9\n"
        "      10\n"
        "      11\n"
        "      (a) equality;\n"
        "\n"
        "3\n"
    )
    text = clean_layout_text(raw)
    assert "\f" not in text
    # Running heads and page numbers at the page edge are gone.
    assert "Chapter 1: Founding Provisions" not in text
    assert "\n12\n" not in text
    # Numbers in the body of a page are content, not furniture.
    assert "      9\n      10\n      11" in text
    # The text itself is untouched.
    assert "1.    The Republic is one, sovereign state." in text


@pytest.mark.skipif(not CORPUS_TEXT.exists(), reason="corpus text not extracted yet")
def test_constitution_round_trip() -> None:
    text = CORPUS_TEXT.read_text(encoding="utf-8")
    chunks = chunk_text("sa-constitution-1996", text)

    assert len(list(iter_sections(text))) == 243
    _assert_exact(text, chunks)

    s35 = [c for c in chunks if c.section == 35]
    assert [c.subsection for c in s35][:2] == ["1", "2"]
    arrest = next(c for c in s35 if c.subsection == "1")
    assert "allegedly committing an offence" in arrest.text
    assert "to remain silent" in arrest.text

    # No page furniture survived into a quotable chunk. (Bare digits inside a
    # page are content — the non-derogable-rights table is built from them —
    # so only the page-edge removal is asserted, in the test above.)
    for chunk in chunks:
        assert "\f" not in chunk.text
        assert not any(line.startswith("Chapter ") and ": " in line
                       for line in chunk.text.splitlines())


@pytest.mark.skipif(not CORPUS_TEXT.exists(), reason="corpus text not extracted yet")
def test_constitution_ingests_into_a_queryable_db(tmp_path: Path) -> None:
    text = CORPUS_TEXT.read_text(encoding="utf-8")
    conn = db.init(tmp_path / "corpus.db")
    count = ingest_document(
        conn,
        {**META, "doc_id": "sa-constitution-1996", "title": "Constitution"},
        text,
        sha256=hashlib.sha256(text.encode()).hexdigest(),
    )
    assert count > 200

    rows = conn.execute(
        """SELECT c.section, c.subsection FROM chunks_fts f
           JOIN chunks c ON c.rowid = f.rowid
           WHERE chunks_fts MATCH 'detained' AND c.section = '35' LIMIT 5"""
    ).fetchall()
    assert rows, "FTS should find section 35 by its words"
    conn.close()
