"""Hybrid retrieval: FTS5 BM25 + embedding cosine, fused with RRF.

Two independent rankings answer two different questions. BM25 finds the chunks
that contain the query's words ("detained", "arrested"); cosine finds the chunks
that mean the same thing even when the wording differs ("held in custody").
Reciprocal-rank fusion merges them without pretending their scores share a
scale (BM25 is unbounded and corpus-dependent; cosine is bounded).

The floor matters more than the ranking. A lawyer's question may have no answer
in the corpus, so `search` is allowed to return `[]`: a chunk is only a
candidate if it clears the cosine floor or genuinely matched a query term, and
`MIN_COSINE` was calibrated on this corpus so off-topic questions fall below it.

A question that names a section ("s 35", "section 35(2)") is not ranked at all.
The citation is a locator: the named section's chunks are looked up in `chunks`
and shown, named subsection first, with no embedding and no BM25 — "section" and
"rights" occur in almost every section, so the words alone cannot find it. If the
corpus does not hold the section, retrieval falls back to fusion (and then to the
floor); nothing is invented.

Oversized chunks are clipped before they reach a prompt. `s 76(1)` is 2,955
characters because it enumerates provincial powers; sending it whole would blow
the budget measured in `docs/PROMPT_BUDGET.md`. `passage()` returns the best
window of whole lines/sentences, with offsets relative to the chunk, so the
clipped passage is still a byte-exact slice of the ingested text and can be
verified by `quote.verify_quote`.
"""

from __future__ import annotations

import argparse
import re
import sqlite3
import sys
from dataclasses import dataclass, replace
from typing import Callable, Iterable, Sequence

import numpy as np

from . import db
from .config import Config
from .embed import from_blob
from .ollama import Ollama

Embedder = Callable[[str], list[float]]
# (question, passages) -> one relevance score per passage, higher is better.
Reranker = Callable[[str, Sequence[str]], list[float]]

# Reciprocal-rank fusion constant (the value from the original RRF paper).
RRF_K = 60

# Calibrated on this corpus (nomic-embed-text, 27 Nov 2026): the best chunk for
# an on-topic question scored 0.67-0.83, the best for an off-topic one 0.41-0.50.
# A passage at or above this floor is answered; below it the result is either
# flagged as a weak match or not returned at all.
MIN_COSINE = 0.60

# A retrieved passage must fit an answer prompt alongside the question. At 700
# three passages were ~2,000 chars, two thirds of the prompt, and prompt eval is
# the dominant cost on this CPU; 450 still holds a full clause or two.
MAX_PASSAGE_CHARS = 450

# How many candidates each ranker contributes before fusion.
POOL = 50

_WORD = re.compile(r"[a-z][a-z0-9'-]+")
_SENTENCE_END = re.compile(r"(?<=[.;:])\s+(?=[A-Z(“])")

# "s 35", "s. 76(1)", "section 35(2)", "s35": the user typed a citation. That
# is a locator, not a topic: the words a section reference carries ("section",
# "rights") are too common in a statute to rank the section it names, so the
# named section is looked up directly and shown ahead of the fused ranking.
_SECTION_REF = re.compile(
    r"(?<!['\u2019])\b(?:sections|section|sec|ss|s)\.?\s*(\d{1,4})(?![a-z0-9])"
    r"(?:\s*\(\s*(\d{1,3}[a-z]?)\s*\))?",
    re.IGNORECASE,
)

STOPWORDS = frozenset("""
a about above after again against all am an and any are as at be because been
before being below between both but by can could did do does doing down during
each few for from further had has have having he her here hers herself him
himself his how i if in into is it its itself just me more most my myself no nor
not of off on once only or other our ours ourselves out over own same she should
so some such than that the their theirs them themselves then there these they
this those through to too under until up very was we were what when where which
while who whom why will with would you your yours yourself yourselves best
tell show explain says said say please give need want find
""".split())


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    section: str | None
    subsection: str | None
    heading: str | None
    citation: str
    char_start: int  # absolute offset of `text` in the document
    char_end: int
    text: str  # clipped passage: an exact substring of the stored chunk
    score: float  # fused RRF score
    cosine: float
    bm25: float | None
    rerank: float | None = None  # cross-encoder score, when one was used
    # Which store the passage came from: "corpus" (public law) or "matter"
    # (client material). Carried through to the answer so a citation always says
    # which side of the wall it was read from.
    source: str = "corpus"
    # The whole stored chunk, not the clipped window in `text`. The prompt budget
    # is why a passage is 450 characters; it is not a reason to hide the rest of
    # the subsection from the reader who is checking the quote.
    chunk_text: str | None = None


@dataclass(frozen=True)
class SectionRef:
    section: str
    subsection: str | None


def section_reference(query: str) -> SectionRef | None:
    """The section the question names, if it names one ("s 35", "section 35(2)")."""
    match = _SECTION_REF.search(query)
    if match is None:
        return None
    return SectionRef(section=match.group(1), subsection=match.group(2))


def _section_ids(conn: sqlite3.Connection, ref: SectionRef, limit: int,
                 document_id: str | None = None) -> list[str]:
    """The chunks of the named section, the named subsection first.

    Section numbers are only unique inside an instrument: a second document with
    its own s 3 is not the same s 3. Results are ordered by the document's
    ingestion order so two instruments are never interleaved into one result
    set, and `document_id` narrows the lookup to one of them.
    """
    sql = """SELECT c.id FROM chunks c JOIN documents d ON d.id = c.document_id
             WHERE c.section = ?"""
    params: list[Any] = [ref.section]
    if document_id:
        sql += " AND c.document_id = ?"
        params.append(document_id)
    sql += " ORDER BY d.rowid, (c.subsection = ?) DESC, c.ordinal LIMIT ?"
    params += [ref.subsection or "", limit]
    return [row["id"] for row in conn.execute(sql, params)]


def document_hint(conn: sqlite3.Connection, query: str) -> str | None:
    """The document the question names, if it names one.

    "section 35 of the Constitution" names an instrument; "section 35" does not.
    Only title words of five letters or more are considered, and the first
    document in ingestion order wins, so the answer is deterministic.
    """
    lowered = query.lower()
    for row in conn.execute("SELECT id, title FROM documents ORDER BY rowid"):
        words = [w for w in _WORD.findall((row["title"] or "").lower())
                 if len(w) >= 5 and w not in STOPWORDS]
        if any(word in lowered for word in words):
            return row["id"]
    return None


def _document_chunk_ids(conn: sqlite3.Connection, document_id: str) -> set[str]:
    return {row["id"] for row in conn.execute(
        "SELECT id FROM chunks WHERE document_id = ?", (document_id,))}


def terms(query: str) -> list[str]:
    """Query words worth matching: no stopwords, no one/two-letter noise."""
    seen: list[str] = []
    for word in _WORD.findall(query.lower()):
        if len(word) < 3 or word in STOPWORDS or word in seen:
            continue
        seen.append(word)
    return seen


def fts_match(query_terms: Iterable[str]) -> str | None:
    """An FTS5 OR query, each term quoted so punctuation cannot be syntax."""
    quoted = [f'"{t}"' for t in query_terms]
    return " OR ".join(quoted) if quoted else None


def _cosine_scores(conn: sqlite3.Connection, query_vec: list[float]) -> dict[str, float]:
    rows = conn.execute("SELECT chunk_id, dim, vec FROM vectors").fetchall()
    if not rows:
        return {}
    query = np.asarray(query_vec, dtype=np.float32)
    if query.size == 0:
        raise ValueError("embedder returned an empty query vector")
    matrix = np.stack([from_blob(row["vec"]) for row in rows])
    if matrix.shape[1] != query.size:
        raise ValueError(
            f"query vector has {query.size} dimensions, the table holds "
            f"{matrix.shape[1]}; re-embed with the configured model"
        )
    denom = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query)
    sims = np.divide(matrix @ query, denom, out=np.zeros(len(rows), dtype=np.float32),
                     where=denom != 0)
    return {row["chunk_id"]: float(sim) for row, sim in zip(rows, sims)}


def _bm25_scores(conn: sqlite3.Connection, match: str, limit: int) -> dict[str, float]:
    # FTS5's bm25() is negative and lower is better (SQLite orders ASC).
    rows = conn.execute(
        """SELECT c.id AS chunk_id, bm25(chunks_fts) AS score
           FROM chunks_fts f JOIN chunks c ON c.rowid = f.rowid
           WHERE chunks_fts MATCH ? ORDER BY score LIMIT ?""",
        (match, limit),
    ).fetchall()
    return {row["chunk_id"]: -float(row["score"]) for row in rows}


def _ranked(scores: dict[str, float], limit: int) -> list[str]:
    return [k for k, _ in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:limit]]


def _segments(text: str, target: int) -> list[tuple[int, int]]:
    """Split text into line/sentence spans no longer than `target` where possible."""
    out: list[tuple[int, int]] = []
    pos = 0
    for line in text.splitlines(keepends=True):
        start, end = pos, pos + len(line.rstrip("\n"))
        pos += len(line)
        if end - start <= target:
            out.append((start, end))
            continue
        # A long line (a wrapped proviso) is broken at sentence punctuation.
        cursor = start
        for boundary in _SENTENCE_END.finditer(text, start, end):
            out.append((cursor, boundary.start()))
            cursor = boundary.start() + len(boundary.group())
        if cursor < end:
            out.append((cursor, end))
    return [(s, e) for s, e in out if e > s]


def _clean_start(text: str, start: int) -> bool:
    """Does a window begin at a unit boundary rather than a wrapped fragment?

    `-layout` extraction splits the non-derogable-rights table into column
    fragments, so one line can literally begin "rity of the person". A window
    that starts at a paragraph, list item or capitalised line reads as prose.
    """
    if start == 0:
        return True
    if text[start - 1] != "\n":
        return False
    lead = text[start:start + 40].lstrip()
    return bool(lead) and (lead[0].isupper() or lead[0].isdigit() or lead[0] in "(“")


def passage(text: str, query_terms: Iterable[str], max_chars: int = MAX_PASSAGE_CHARS) -> tuple[int, int]:
    """The best `max_chars` window of `text`, as chunk-relative offsets.

    Windows are built from whole lines/sentences so a clipped passage never
    starts mid-clause. A clean unit boundary is worth half a term hit, so the
    passage prefers readable prose over a scrambled table fragment; ties go to
    the earliest window, which keeps retrieval deterministic.
    """
    if len(text) <= max_chars:
        return 0, len(text)

    wanted = {t for t in query_terms}
    segments = _segments(text, max_chars)
    best = (0, 0)
    best_score = -1.0
    # Every segment is a possible start, extended as far as the budget allows,
    # so a short closing paragraph can still be a window of its own.
    for start_i in range(len(segments)):
        start = segments[start_i][0]
        end_i = start_i
        while (end_i + 1 < len(segments)
               and segments[end_i + 1][1] - start <= max_chars):
            end_i += 1
        window = text[start:segments[end_i][1]]
        lowered = window.lower()
        score = sum(1 for term in wanted if term in lowered)
        if _clean_start(text, start):
            score += 0.5
        if score > best_score:
            best_score = score
            best = (start, segments[end_i][1])

    start, end = best
    if end - start > max_chars:  # one unbreakable segment longer than the budget
        end = start + max_chars
        while end > start and text[end - 1].isalnum() and text[end:end + 1].isalnum():
            end -= 1
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _hit(conn: sqlite3.Connection, chunk_id: str, *, score: float, cosine: float,
         bm25: float | None, query_terms: list[str], max_chars: int) -> Hit | None:
    row = conn.execute(
        """SELECT c.id, c.section, c.subsection, c.heading_path, c.char_start,
                  c.char_end, c.text, d.title, d.citation
           FROM chunks c JOIN documents d ON d.id = c.document_id
           WHERE c.id = ?""",
        (chunk_id,),
    ).fetchone()
    if row is None:
        return None
    offset, end = passage(row["text"], query_terms, max_chars)
    return Hit(
        chunk_id=row["id"],
        section=row["section"],
        subsection=row["subsection"],
        heading=row["heading_path"],
        citation=row["citation"] or row["title"],
        char_start=row["char_start"] + offset,
        char_end=row["char_start"] + end,
        text=row["text"][offset:end],
        chunk_text=row["text"],
        score=round(score, 4),
        cosine=round(cosine, 4),
        bm25=round(bm25, 3) if bm25 is not None else None,
    )


def rerank_text(hit: Hit) -> str:
    """What the cross-encoder sees: the section's heading, then the passage.

    The citation is deliberately left out. Every passage would open with the
    same "Constitution of the Republic of South Africa, 1996", which is noise to
    a pair scorer, whereas the heading ("Human dignity") is the single most
    informative string a terse statutory clause has.
    """
    return f"{hit.heading}: {hit.text}" if hit.heading else hit.text


def search(conn: sqlite3.Connection, query: str, embedder: Embedder | None, *,
           top_k: int = 5, min_cosine: float = MIN_COSINE,
           max_chars: int = MAX_PASSAGE_CHARS, pool: int = POOL,
           document_id: str | None = None,
           rerank: Reranker | None = None,
           min_rerank: float | None = None,
           rerank_pool: int = 20,
           rerank_order: bool = False) -> list[Hit]:
    """Fused retrieval, or `[]` when nothing clears the relevance floor.

    A candidate is admitted by citation (the question names its section) or by
    meaning (cosine >= `min_cosine`). Words do not admit a chunk on their own:
    BM25 ranks inside the admissible set rather than adding to it. A question
    outside the corpus shares ordinary nouns with some section ("businesses",
    "employees", "years"), and a single shared noun is not evidence that the
    section answers it.

    With no embedder there is no semantic evidence to gate on, so the FTS
    ranking is used as-is; that is the offline/lexical path, not the default.

    `rerank` re-scores the top `rerank_pool` fused candidates as (question,
    heading + passage) pairs. With `min_rerank`, anything the cross-encoder
    scores below the threshold is dropped, and an empty result becomes an
    abstain. Fusion is unchanged: the cross-encoder filters what retrieval
    already admitted, it does not widen the net.

    `rerank_order` is off by default and that is a measurement, not caution:
    letting this model reorder the results dropped recall@1 from 0.667 to 0.515
    on the golden set, because it prefers a long passage that shares the
    question's words over the short clause that answers it ("right to life"
    lost to "freedom and security of the person"). Its scores separate answers
    from near-misses well; its ordering does not. So it gates, and fusion ranks.
    """
    wanted = terms(query)

    # A citation in the question is evidence on its own, and it needs neither
    # ranker: the section exists in the corpus or it does not. Returning here is
    # also what makes a bare "s 35" cheap, since no text has to be embedded.
    ref = section_reference(query)
    # A named instrument scopes the citation lookup; without one, a section
    # number that exists in more than one document stays grouped by document
    # rather than being interleaved.
    cited = _section_ids(conn, ref, top_k, document_id or document_hint(conn, query)) \
        if ref is not None else []
    if cited:
        hits = []
        for chunk_id in cited:
            # No embedder and no BM25 ran, so `cosine` is 0.0 by construction:
            # the section was cited, not ranked.
            hit = _hit(conn, chunk_id, score=1.0 / (RRF_K + 1), cosine=0.0,
                       bm25=None, query_terms=wanted, max_chars=max_chars)
            if hit is not None:
                hits.append(hit)
        if hits:
            return hits

    match = fts_match(wanted)
    bm25 = _bm25_scores(conn, match, pool) if match else {}
    cosine = _cosine_scores(conn, embedder(query)) if embedder else {}

    allowed = _document_chunk_ids(conn, document_id) if document_id else None
    vector_ids = [k for k in _ranked(cosine, pool)
                  if cosine[k] >= min_cosine
                  and (allowed is None or k in allowed)]
    # The floor applies to both rankers. A chunk above it is admissible whether
    # a word matched or not; a chunk below it is not admissible just because a
    # word matched.
    bm25_ids = [k for k in _ranked(bm25, pool)
                if (embedder is None or cosine.get(k, 0.0) >= min_cosine)
                and (allowed is None or k in allowed)]
    if not vector_ids and not bm25_ids:
        return []

    fused: dict[str, float] = {}
    for rank, chunk_id in enumerate(vector_ids, start=1):
        fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank)
    for rank, chunk_id in enumerate(bm25_ids, start=1):
        fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank)

    limit = max(top_k, rerank_pool) if rerank is not None else top_k
    hits = []
    for chunk_id in _ranked(fused, limit):
        hit = _hit(conn, chunk_id, score=fused[chunk_id],
                   cosine=cosine.get(chunk_id, 0.0), bm25=bm25.get(chunk_id),
                   query_terms=wanted, max_chars=max_chars)
        if hit is not None:
            hits.append(hit)
    if rerank is not None and hits:
        hits = _reranked(rerank, query, hits, top_k=top_k, min_rerank=min_rerank,
                         order=rerank_order)
    return hits


def _reranked(reranker: Reranker, query: str, hits: list[Hit], *,
              top_k: int, min_rerank: float | None,
              order: bool = False) -> list[Hit]:
    """Score each pair, drop the weak ones, and only reorder on request."""
    scores = reranker(query, [rerank_text(hit) for hit in hits])
    if len(scores) != len(hits):
        raise ValueError(
            f"reranker returned {len(scores)} scores for {len(hits)} passages"
        )
    scored = [replace(hit, rerank=score) for hit, score in zip(hits, scores)]
    if min_rerank is not None:
        scored = [hit for hit in scored if hit.rerank >= min_rerank]
    if order:
        scored.sort(key=lambda hit: hit.rerank, reverse=True)
    return scored[:top_k]


def show(hits: list[Hit]) -> str:
    if not hits:
        return "no chunk clears the relevance floor — abstain"
    lines = []
    for i, hit in enumerate(hits, start=1):
        where = f"s {hit.section}" + (f"({hit.subsection})" if hit.subsection else "")
        lines.append(
            f"{i}. {hit.citation}, {where}  [{hit.chunk_id}]  "
            f"score={hit.score:.4f} cos={hit.cosine:.3f} bm25={hit.bm25}"
        )
        if hit.heading:
            lines.append(f"   {hit.heading}")
        lines.append(f"   chars {hit.char_start}–{hit.char_end} ({len(hit.text)} chars)")
        for text_line in hit.text.splitlines():
            lines.append(f"   | {text_line}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Hybrid search over the corpus")
    ap.add_argument("query", nargs="+")
    ap.add_argument("--db", default=None, help="default: <root>/corpus/corpus.db")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--min-cosine", type=float, default=MIN_COSINE)
    ap.add_argument("--chars", type=int, default=MAX_PASSAGE_CHARS)
    args = ap.parse_args(argv)

    cfg = Config.load()
    client = Ollama(cfg)
    conn = db.init(args.db or cfg.corpus_db)
    try:
        query = " ".join(args.query)
        hits = search(conn, query, client.embed, top_k=args.top,
                      min_cosine=args.min_cosine, max_chars=args.chars)
        print(f"query: {query}\n")
        print(show(hits))
        return 0
    finally:
        conn.close()


if __name__ == "__main__":
    sys.exit(main())
