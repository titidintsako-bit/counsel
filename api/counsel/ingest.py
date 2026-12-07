"""Deterministic ingestion: corpus text -> chunks -> SQLite.

No model, no embedding, no network. The contract this module exists to keep is
that every chunk's `text` is exactly `document_text[char_start:char_end]`, so a
citation can be re-sliced from the stored source and verified later
(`quote.slice_offsets` / `quote.verify_quote`).

Chunking is by legal structure, not by paragraph count:

  section 35           -> section number, title on the line above it
    35(1), 35(2), ...  -> one chunk per numbered subsection
    no subsections     -> one chunk for the section body

An Act's citation unit is the section or subsection, so that is the retrievable
unit; splitting a judgment-like document by blank lines would put two different
subsections in one chunk and cite the wrong one.

`corpus/corpus.db` is a build artifact: each run rebuilds it from the committed
text files. Re-ingesting the same text therefore produces the same database.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

from . import db
from .config import ROOT

# A section starts at a line beginning with its number: "35.   (1)   Everyone…".
SECTION_RE = re.compile(r"^(?P<num>\d{1,3})\.(?=[ \t])(?P<rest>[^\n]*)", re.MULTILINE)

# A numbered subsection, at the start of a line: "(1)   Everyone…".
SUBSECTION_RE = re.compile(r"^[ \t]*\((?P<num>\d{1,2})\)(?=[ \t])")

# A line that is only a reference to another provision, such as the wrapped
# tail "(1) (c)." of "…a list envisaged in subsection / (1) (c)."
REFERENCE_TAIL = re.compile(r"^\(\w+\)[.;,)]?$")

# A line that cannot be a section title: a chapter/schedule heading, or the
# tail of the previous section's prose.
NOT_A_TITLE = re.compile(r"^(?:CHAPTER|Chapter|SCHEDULE|Schedule|PREAMBLE|INDEX|Part|PART)\b")
TITLE_ENDINGS = (".", ":", ";", ",", "—", "-")

# Where the numbered sections stop. The heading is indented in the layout text.
SCHEDULE_START = re.compile(r"^[ \t]*(?:SCHEDULE|Schedule)[ \t]+\d", re.MULTILINE)

MANIFEST_FIELDS = (
    "doc_id",
    "title",
    "citation",
    "doc_type",
    "year",
    "source_url",
    "retrieved_on",
    "corpus_version",
    "licence_note",
    "source_path",
    "pages",
)


@dataclass(frozen=True)
class Section:
    number: int
    title: str | None
    start: int  # first character of the heading block (title, else number)
    body_start: int  # first character after "35."
    body_end: int  # first character of the next section's heading


@dataclass(frozen=True)
class Chunk:
    id: str
    section: int | None
    subsection: str | None
    heading: str | None
    char_start: int
    char_end: int
    text: str


def _line_start(text: str, pos: int) -> int:
    return text.rfind("\n", 0, pos) + 1


def _previous_line(text: str, line_start: int) -> tuple[int, str] | None:
    """The nearest non-empty line above `line_start`, with its offset."""
    pos = line_start
    while pos > 0:
        end = pos - 1
        start = text.rfind("\n", 0, end) + 1
        if end > start or text[start:end].strip():
            if text[start:end].strip():
                return start, text[start:end].strip()
        pos = start
    return None


def heading_span(text: str, marker_start: int) -> tuple[str | None, int]:
    """The section title above a numbered marker, and where that block begins.

    The PDF sets the title above the number ("Arrested, detained and accused
    persons" / "35."), so the title belongs to the section that follows it.
    """
    line = _line_start(text, marker_start)
    previous = _previous_line(text, line)
    if previous is None:
        return None, line
    start, candidate = previous
    if NOT_A_TITLE.match(candidate) or candidate.endswith(TITLE_ENDINGS):
        return None, line
    return candidate, start


# A consolidated Act can lose a section to repeal, so numbering may skip a few.
# A whole year ("2002.") or a schedule restarting at 1 is further away than this.
MAX_SECTION_GAP = 20


def _markers(text: str) -> list[re.Match[str]]:
    """Section markers, accepted only in increasing order from section 1.

    The numbering test is what keeps schedule items (which restart at 1),
    amendment years and cross-references ("in terms of section 35.") out of
    the section list.
    """
    accepted: list[re.Match[str]] = []
    last = 0
    for match in SECTION_RE.finditer(text):
        number = int(match.group("num"))
        if last == 0 and number != 1:
            continue
        if last and not 0 < number - last <= MAX_SECTION_GAP:
            continue
        accepted.append(match)
        last = number
    return accepted


def iter_sections(text: str) -> Iterator[Section]:
    markers = _markers(text)
    for i, marker in enumerate(markers):
        title, start = heading_span(text, marker.start())
        if i + 1 < len(markers):
            _, body_end = heading_span(text, markers[i + 1].start())
        else:
            schedule = SCHEDULE_START.search(text, marker.end())
            body_end = schedule.start() if schedule else len(text)
        yield Section(
            number=int(marker.group("num")),
            title=title,
            start=start,
            body_start=marker.start("rest"),
            body_end=body_end,
        )


def _lines(text: str, start: int, end: int) -> Iterator[tuple[int, str]]:
    pos = start
    while pos < end:
        newline = text.find("\n", pos, end)
        stop = end if newline == -1 else newline
        yield pos, text[pos:stop]
        pos = stop + 1


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    """Shrink a span to its content, never its whitespace."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _chunk(doc_id: str, section: Section, subsection: str | None,
           text: str, start: int, end: int) -> Chunk | None:
    start, end = _trim(text, start, end)
    if start >= end:
        return None
    suffix = f"({subsection})" if subsection else ""
    return Chunk(
        id=f"{doc_id}:s{section.number}{suffix}",
        section=section.number,
        subsection=subsection,
        heading=section.title,
        char_start=start,
        char_end=end,
        text=text[start:end],
    )


def chunk_section(doc_id: str, section: Section, text: str) -> list[Chunk]:
    """One chunk per numbered subsection, or one for the whole section."""
    marks: list[tuple[int, str]] = []
    expected = 0
    for offset, line in _lines(text, section.body_start, section.body_end):
        match = SUBSECTION_RE.match(line)
        if not match:
            continue
        number = match.group("num")
        # A real subsection is numbered in sequence and carries its own text; a
        # hard-wrapped cross-reference is neither, and is left inside the
        # previous chunk where it belongs.
        tail = line[match.end():].strip()
        if int(number) < expected or REFERENCE_TAIL.match(tail):
            continue
        expected = int(number) + 1
        marks.append((offset + match.start("num") - 1, number))

    if not marks:
        single = _chunk(doc_id, section, None, text, section.body_start, section.body_end)
        return [single] if single else []

    chunks: list[Chunk] = []
    # Text between the section number and its first subsection (rare, but it is
    # substantive where it occurs) stays quotable as the section itself.
    lead = _chunk(doc_id, section, None, text, section.body_start, marks[0][0])
    if lead:
        chunks.append(lead)
    for i, (start, number) in enumerate(marks):
        end = marks[i + 1][0] if i + 1 < len(marks) else section.body_end
        piece = _chunk(doc_id, section, number, text, start, end)
        if piece:
            chunks.append(piece)
    return chunks


def chunk_text(doc_id: str, text: str) -> list[Chunk]:
    """Chunk one document, with no gaps and no overlap between chunks.

    A duplicate id means the structure parse went wrong (typically a schedule
    numbered like a section), so it is an error rather than an overwrite.
    """
    chunks: list[Chunk] = []
    seen: set[str] = set()
    for section in iter_sections(text):
        for chunk in chunk_section(doc_id, section, text):
            if chunk.id in seen:
                raise ValueError(
                    f"duplicate chunk id {chunk.id!r}: the section parse is wrong"
                )
            seen.add(chunk.id)
            chunks.append(chunk)
    return chunks


# Matter documents are prose, not numbered sections: chunking by paragraph is
# the best unit that still has stable byte offsets. Targets are character
# counts, chosen so a chunk is a passage (one prompt block), not a chapter.
PARAGRAPH_TARGET = 1200
PARAGRAPH_MAX = 2400


def _paragraph_blocks(text: str) -> Iterator[tuple[int, int]]:
    """Spans between blank lines, trimmed, skipping empty blocks."""
    pos = 0
    for match in re.finditer(r"\n[ \t]*\n", text):
        start, end = _trim(text, pos, match.start())
        if start < end:
            yield start, end
        pos = match.end()
    start, end = _trim(text, pos, len(text))
    if start < end:
        yield start, end


def _split_long(text: str, start: int, end: int) -> Iterator[tuple[int, int]]:
    """Break an oversized block at sentence or word boundaries."""
    while end - start > PARAGRAPH_MAX:
        window = text[start:start + PARAGRAPH_TARGET]
        cut = max(window.rfind(". "), window.rfind("; "), window.rfind("\n"))
        if cut < PARAGRAPH_TARGET // 2:
            cut = window.rfind(" ")
        if cut <= 0:
            cut = PARAGRAPH_TARGET
        piece_end = start + cut + 1 if text[start + cut:start + cut + 1] in {".", ";"} else start + cut
        piece_end = max(piece_end, start + 1)
        span = _trim(text, start, piece_end)
        if span[0] < span[1]:
            yield span
        start, end = _trim(text, piece_end, end)
    if start < end:
        yield start, end


def paragraph_chunks(doc_id: str, text: str) -> list[Chunk]:
    """Chunk prose into paragraph passages, keeping byte-exact spans.

    Small adjacent paragraphs are merged up to `PARAGRAPH_TARGET` so a short
    clause is not a passage on its own; oversized paragraphs are split. Ids are
    positional (`<doc>:p3`), because a matter document has no section numbers to
    cite, and the offsets still slice the stored text exactly.
    """
    spans: list[tuple[int, int]] = []
    start: int | None = None
    end = 0
    for block_start, block_end in _paragraph_blocks(text):
        if start is None:
            start, end = block_start, block_end
            continue
        if block_end - start <= PARAGRAPH_TARGET:
            end = block_end
            continue
        spans.append((start, end))
        start, end = block_start, block_end
    if start is not None:
        spans.append((start, end))

    pieces: list[tuple[int, int]] = []
    for span_start, span_end in spans:
        pieces.extend(_split_long(text, span_start, span_end))

    chunks: list[Chunk] = []
    for number, (piece_start, piece_end) in enumerate(pieces, start=1):
        piece_start, piece_end = _trim(text, piece_start, piece_end)
        if piece_start >= piece_end:
            continue
        chunks.append(
            Chunk(
                id=f"{doc_id}:p{number}",
                section=None,
                subsection=None,
                heading=None,
                char_start=piece_start,
                char_end=piece_end,
                text=text[piece_start:piece_end],
            )
        )
    return chunks


def manifest_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        missing = set(MANIFEST_FIELDS) - set(reader.fieldnames or ())
        if missing:
            raise SystemExit(f"{path}: missing columns {sorted(missing)}")
        return [row for row in reader if (row.get("doc_id") or "").strip()]


def ingest_document(conn: sqlite3.Connection, meta: dict[str, Any], text: str, *,
                    sha256: str,
                    chunker: Callable[[str, str], list[Chunk]] | None = None) -> int:
    """Insert one document and its chunks. The database must not hold it yet.

    `chunker` defaults to the statute parser. Matter documents are prose, not
    numbered sections, so `paragraph_chunks` is passed for them.
    """
    existing = conn.execute(
        "SELECT 1 FROM documents WHERE id=?", (meta["doc_id"],)
    ).fetchone()
    if existing:
        raise ValueError(f"{meta['doc_id']} is already ingested; rebuild the corpus")

    db.add_document(
        conn,
        id=meta["doc_id"],
        doc_type=meta["doc_type"],
        title=meta["title"],
        citation=meta.get("citation") or None,
        court=None,
        year=meta.get("year") or None,
        date_judgment=None,
        source_path=meta.get("source_path") or None,
        sha256=sha256,
        pages=meta.get("pages") or None,
        corpus_version=meta.get("corpus_version") or None,
        licence_note=meta.get("licence_note") or None,
    )

    chunks = (chunker or chunk_text)(meta["doc_id"], text)
    db.add_chunks(
        conn,
        [
            {
                "id": chunk.id,
                "document_id": meta["doc_id"],
                "ordinal": ordinal,
                "section": str(chunk.section) if chunk.section is not None else None,
                "subsection": chunk.subsection,
                "page": None,
                "char_start": chunk.char_start,
                "char_end": chunk.char_end,
                "heading_path": chunk.heading,
                "text": chunk.text,
            }
            for ordinal, chunk in enumerate(chunks)
        ],
    )
    return len(chunks)


def ingest_corpus(corpus_dir: Path, db_path: Path, *, manifest: str = "manifest.csv",
                  only: str | None = None) -> dict[str, int]:
    """Rebuild the corpus database from the manifest and the committed text."""
    if db_path.exists():
        db_path.unlink()
    conn = db.init(db_path)
    counts: dict[str, int] = {}
    try:
        for meta in manifest_rows(corpus_dir / manifest):
            if only and meta["doc_id"] != only:
                continue
            source = ROOT / meta["source_path"]
            data = source.read_bytes()
            counts[meta["doc_id"]] = ingest_document(
                conn, meta, data.decode("utf-8"),
                sha256=hashlib.sha256(data).hexdigest(),
            )
        conn.execute("INSERT INTO chunks_fts (chunks_fts) VALUES ('optimize')")
        conn.commit()
    finally:
        conn.close()
    return counts


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Ingest corpus text into SQLite")
    ap.add_argument("--corpus", type=Path, default=ROOT / "corpus")
    ap.add_argument("--db", type=Path, default=None,
                    help="default: <corpus>/corpus.db")
    ap.add_argument("--doc", default=None, help="ingest a single doc_id")
    args = ap.parse_args(argv)

    db_path = args.db or args.corpus / "corpus.db"
    counts = ingest_corpus(args.corpus, db_path, only=args.doc)
    if not counts:
        print("nothing ingested: manifest has no matching rows", file=sys.stderr)
        return 1
    for doc_id, n in counts.items():
        print(f"{doc_id}: {n} chunks")
    print(f"-> {db_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
