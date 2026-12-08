"""Phase 3: cite-or-abstain answering over retrieved passages.

The model never writes the answer. It is shown at most three passages from
`retrieve.search` and asked for exactly two things: the `chunk_id` of the
passage that answers the question, and a phrase copied from that passage.

Everything after that is server-side and deterministic:

1. the `chunk_id` must be one of the passages the model was actually shown, so
   a fabricated section cannot be cited;
2. the phrase is checked against the stored passage with
   `quote.verify_quote`, which accepts an exact substring (or the same text
   after whitespace/typographic normalisation) and rejects a near miss;
3. the returned quote is not the model's string but the stored bytes between
   the matched offsets, so `char_start`/`char_end` address the source document
   exactly and the quote is byte-for-byte the ingested text;
4. the stored quote must fall inside the length window the prompt asks for
   (`MIN_QUOTE_CHARS`-`MAX_QUOTE_CHARS`). A fragment of two or three words
   cannot locate a passage, so the window is checked here rather than only
   requested in the instructions.

If retrieval is empty, the model declines, the span is not in the passage, or
the phrase does not verify, the result is an abstain. There is no path that
returns model prose as an answer.

The prompt budget is bounded by construction: `MAX_PASSAGE_CHARS` per passage
and `MAX_CONTEXT_CHARS` in total, which keeps the prompt near the 600-800 token
target in `docs/PROMPT_BUDGET.md` instead of growing with the corpus.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import time
from dataclasses import asdict, dataclass, replace
from typing import Any, Callable

from .config import Config
from .ollama import Ollama
from .quote import canonical_citation, verify_quote
from .retrieve import (
    MAX_PASSAGE_CHARS,
    MIN_COSINE,
    Embedder,
    Hit,
    Reranker,
    search,
)

# One prompt, one question, three passages: the shape measured in the budget doc.
DEFAULT_TOP_K = 3
# Three 450-char passages plus their one-line headers. Passage text is ~68% of
# the prompt, and prompt eval on this CPU is the dominant cost of an ask, so the
# budget is trimmed to what locating a quote needs.
MAX_CONTEXT_CHARS = 1500

# Enough for a JSON object with a locator and a copied phrase, and not enough
# for the model to start writing an essay around it.
ASK_NUM_PREDICT = 200

# The length window the prompt asks for, enforced server-side as well, and kept
# equal to the numbers in INSTRUCTIONS: 20-300 characters. Below the minimum a
# fragment cannot locate a passage ("to remain silent;" is 17 characters);
# above the maximum it is an answer rather than a locator.
MIN_QUOTE_CHARS = 20
MAX_QUOTE_CHARS = 300

THINK_CLOSE = "</think>"

# Deliberately terse: every token here is prompt eval before the first output
# token, and on this CPU that is the expensive part of an ask.
INSTRUCTIONS = """\
You locate statute text. Never answer from memory, never paraphrase.

Choose the ONE passage below that best answers the question, then copy a full
clause from it exactly as printed, 20-300 characters, no ellipses, no edits, no
quotation marks. A short fragment is rejected. If no passage answers, decline.

Reply with JSON only, using the id without its brackets:
{"chunk_id": "<id>", "quote": "<copied exactly>"}
{"chunk_id": null, "quote": ""}
"""

# A locator, not a writer: prompt -> raw model content.
Locator = Callable[[str], str]

ABSTAIN_TEXT = {
    "no-passages": "No passage in the corpus answers this question.",
    "model-abstained": "The retrieved text does not answer this question.",
    "unparseable": "The model did not return a usable locator.",
    "unknown-locator": "The model cited a passage it was not shown.",
    "quote-too-short": "The quoted phrase is too short to locate the passage.",
    "unverified": "The quoted phrase is not in the retrieved text.",
}

ABSTAIN_NOTE = "Counsel abstains rather than answer from memory."

# ------------------------------------------------------------------
# Judges: qwen3:4b decides whether a retrieved passage really answers the
# question. `ask()` asks it once per passage; the batched form below hands it
# all three passages in one call and is kept because it was measured, not
# because it is faster.
# ------------------------------------------------------------------
# Judging is JSON-constrained on purpose. qwen3:4b ignores think:false on a
# plain "answer yes or no" prompt and spends its whole budget reasoning aloud
# (measured: 200 tokens, 28 s, no verdict, no </think> marker). With format=json
# and the reply shape spelled out it emits the verdict as its first tokens.
#
# Batching was tried on the theory that a judgement is dominated by prompt eval
# and per-call overhead. It is not: three separate calls measured 4.6 s for three
# passages against 10.3 s for one call carrying all three (interleaved on ten
# golden rows), because the batched reply copies three labels where a single
# call answers in five tokens, and the passage text is paid either way. It is
# also stricter on the golden set (77 of 200 passages accepted against 110,
# recall@3 0.652 against 0.742), so `ask()` keeps one call per passage and
# `eval/retrieval_eval.py --judge-batch` exists only to reproduce this.
#
# The reply is keyed by the passage label (`s 25(5)`) rather than a positional
# boolean array, because a template like `[true, false, false]` is copied rather
# than filled: with a positional array the model returned that exact shape for a
# one-passage prompt, and answered the first passage "true" on rows whose
# single-passage verdict was "false". A label it has to copy from the header
# cannot be produced without reading the passage.
#
# The section heading is part of each passage because a terse clause is often
# unreadable without it: "Funding for political parties" + "national legislation
# must provide for the funding of political parties" is an answer, while the
# bare fragment was judged not to be one. Measured on the golden set's failures:
# the heading recovers s 104 and s 236 and refuses s 122 on a liquor-licence
# question, which the heading-less prompt accepted.
JUDGE_PROMPT = """Question: {question}

{passages}

Does each passage above itself contain the answer to the question, or does it
only share words with it? Use the section heading to judge. Judge every passage
on its own; more than one may answer. Reply JSON only, one key per passage label:
{{"s <section>": true, "s <section>": false}}"""

# A label-keyed verdict is ~13 tokens because the model copies the label, so 96
# covers three verdicts plus the closing braces without room to reason.
JUDGE_NUM_PREDICT = 96

# The per-passage shape used by `ask()`: one call, one passage, a 5-token
# verdict. Measured cheaper than the batched prompt on this CPU — 4.6 s vs
# 10.3 s for three passages, interleaved on ten golden rows — because prompt
# eval is paid per passage either way and the batched reply must copy three
# labels instead of answering in five tokens.
JUDGE_PASSAGE_PROMPT = """Question: {question}

Passage \u2014 {where}: {heading}
{passage}

Does this passage itself contain the answer to the question, or does it only
share words with it? Use the section heading to judge. Reply JSON only:
{{"answers": true}} if it answers the question, {{"answers": false}} if it does not."""

# A single verdict is ~7 tokens; 12 covers it without room to reason.
JUDGE_PASSAGE_NUM_PREDICT = 12


def as_bool(value: Any) -> bool | None:
    """A JSON boolean, or the same word as a string (qwen3 emits both)."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        word = value.strip().lower()
        if word in {"true", "yes"}:
            return True
        if word in {"false", "no"}:
            return False
    return None


def judge_verdicts(raw: str, hits: list[Hit]) -> list[bool]:
    """One verdict per hit, read from a label-keyed reply; a miss is a no."""
    obj = first_object(strip_reasoning(raw))
    if obj is None:
        return [False] * len(hits)
    if "answers" in obj:  # positional fallback: {"answers": [true, false]}
        return verdict_list(obj["answers"], len(hits))
    labels = {re.sub(r"\s+", " ", key.strip().lower()): value
              for key, value in obj.items()}
    out: list[bool] = []
    for hit in hits:
        want = re.sub(r"\s+", " ", where(hit).lower())
        found = next((value for label, value in labels.items()
                      if label == want or label.startswith(want)), None)
        out.append(as_bool(found) is True)
    return out


def verdict_list(value: Any, count: int) -> list[bool]:
    """Coerce a positional `answers` value into exactly `count` verdicts."""
    if isinstance(value, bool):  # one-passage reply: {"answers": true}
        value = [value]
    elif isinstance(value, dict):  # {"answers": {"1": true, "2": false}}
        value = [v for _, v in sorted(value.items())]
    if not isinstance(value, list):
        return [False] * count
    out = [as_bool(item.get("answers") if isinstance(item, dict) else item) is True
           for item in value]
    return (out + [False] * count)[:count]


def first_object(text: str) -> dict[str, Any] | None:
    """The first complete JSON object in the reply, whatever its keys."""
    for match in re.finditer(r"\{", text):
        depth = 0
        for i in range(match.start(), len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[match.start():i + 1])
                    except ValueError:
                        break
                    if isinstance(obj, dict):
                        return obj
                    break
    return None


def judge_passage(question: str, hit: Hit, client: Any) -> bool:
    """One call, one passage: does this passage itself answer the question?

    Conservative by construction, like `judge_passages`: a transport error, an
    unparseable reply or a missing verdict all mean "no".
    """
    prompt = JUDGE_PASSAGE_PROMPT.format(
        question=question,
        where=where(hit),
        heading=hit.heading or "(no heading)",
        passage=hit.text,
    )
    try:
        raw = client.chat(
            [{"role": "user", "content": prompt}],
            json_mode=True,
            num_predict=JUDGE_PASSAGE_NUM_PREDICT,
            think=False,
        ).content
    except Exception:  # noqa: BLE001 - any failure is conservative
        return False
    obj = first_object(strip_reasoning(raw)) or {}
    return as_bool(obj.get("answers")) is True


def judge_passages(question: str, hits: list[Hit], client: Any) -> list[bool]:
    """One chat call; one verdict per passage, in the order given.

    The batched form, used by `eval/retrieval_eval.py --judge-batch`. It is
    measured slower than `judge_passage` per row (10.3 s against 4.6 s for three
    passages) and stricter on the golden set, so `ask()` does not use it.

    Each passage is judged with its section heading, because a clipped statutory
    clause frequently carries no topic of its own.

    Conservative by construction: a transport error, an unparseable reply or a
    short verdict list all mean "no", so a judge failure abstains rather than
    answering from a passage nothing vouched for.
    """
    if not hits:
        return []
    prompt = JUDGE_PROMPT.format(
        question=question,
        passages="\n\n".join(
            f"Passage {i} \u2014 {where(hit)}: {hit.heading or '(no heading)'}\n{hit.text}"
            for i, hit in enumerate(hits, start=1)
        ),
    )
    try:
        raw = client.chat(
            [{"role": "user", "content": prompt}],
            json_mode=True,
            num_predict=JUDGE_NUM_PREDICT,
            think=False,
        ).content
    except Exception:  # noqa: BLE001 - any failure is conservative
        return [False] * len(hits)
    return judge_verdicts(raw, hits)


@dataclass(frozen=True)
class Citation:
    chunk_id: str
    citation: str
    quote: str  # the stored slice, not the model's string
    display: str  # the same slice with runs of whitespace collapsed, for prose
    char_start: int  # absolute offsets in the source document
    char_end: int
    verified: str  # verbatim | whitespace_only
    source: str = "corpus"  # corpus | matter


@dataclass(frozen=True)
class Answer:
    status: str  # answered | abstain
    answer: str
    citations: tuple[Citation, ...] = ()
    reason: str | None = None
    passages: tuple[Hit, ...] = ()  # exactly what the model was shown
    prompt_chars: int = 0
    elapsed_s: float = 0.0
    model_raw: str = ""
    # Why an abstain happened: the best candidate the floor rejected. Without it
    # "no passage answers this" is indistinguishable from "retrieval is broken",
    # which is exactly the doubt a bare refusal invites.
    nearest: Hit | None = None
    floor: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "answer": self.answer,
            "reason": self.reason,
            "citations": [asdict(c) for c in self.citations],
            "passages": [brief(h) for h in self.passages],
            "nearest": brief(self.nearest) if self.nearest is not None else None,
            "floor": self.floor,
            "prompt_chars": self.prompt_chars,
            "elapsed_s": self.elapsed_s,
        }


def where(hit: Hit) -> str:
    """A human locator for a hit: a section, or the document title for prose."""
    if hit.section is None:
        return hit.citation
    return f"s {hit.section}" + (f"({hit.subsection})" if hit.subsection else "")


def brief(hit: Hit) -> dict[str, Any]:
    """A passage as the client sees it: the clipped prompt window, and the rest."""
    return {
        "chunk_id": hit.chunk_id,
        "source": hit.source,
        "citation": hit.citation,
        "section": hit.section,
        "subsection": hit.subsection,
        "text": hit.text,
        "full_text": hit.chunk_text or hit.text,
        "cosine": hit.cosine,
    }


def build_prompt(question: str, hits: list[Hit]) -> tuple[str, list[Hit]]:
    """The prompt plus the passages that actually fit the budget."""
    blocks: list[str] = []
    used: list[Hit] = []
    spent = 0
    for hit in hits:
        locator = where(hit)
        header = f"[{hit.chunk_id}] {hit.citation}"
        if hit.section is not None and locator != hit.citation:
            header += f", {locator}"
        block = f"{header}\n{hit.text}"
        if used and spent + len(block) > MAX_CONTEXT_CHARS:
            break
        blocks.append(block)
        used.append(hit)
        spent += len(block) + 2
    prompt = "\n\n".join(
        [INSTRUCTIONS.strip(), f"Question: {question.strip()}", "\n\n".join(blocks)]
    )
    return prompt, used


def strip_reasoning(text: str) -> str:
    """Drop a leading ` thinking` block: qwen3 emits one even with think: false."""
    index = text.find(THINK_CLOSE)
    return text[index + len(THINK_CLOSE) :].lstrip() if index >= 0 else text


def json_object(text: str) -> dict[str, Any] | None:
    """The last complete JSON object that has a `chunk_id` key.

    The last one, because a reasoning prefix can contain example objects before
    the reply. Brace-counting rather than a regex keeps nested values intact.
    """
    found: list[dict[str, Any]] = []
    for match in re.finditer(r"\{", text):
        depth = 0
        for i in range(match.start(), len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[match.start() : i + 1])
                    except ValueError:
                        break
                    if isinstance(obj, dict) and "chunk_id" in obj:
                        found.append(obj)
                    break
    return found[-1] if found else None


def chunk_id(value: Any) -> str | None:
    """The model's locator with the decoration its prompt shows stripped.

    The passage header is `[id] ...`, so a model often copies the brackets back
    (`"[sa-constitution-1996:s35(1)]"`). That decoration is the prompt's, not
    part of the id; removing it cannot make a fabricated id match, because the
    result still has to equal a passage the model was shown.
    """
    if not isinstance(value, str):
        return None
    cleaned = value.strip().strip("\"'").strip().strip("[]").strip()
    return cleaned or None


def locate(source: str, quote: str) -> tuple[int, int] | None:
    """The span `quote` occupies in `source`, tolerating PDF whitespace.

    Only whitespace can differ: the quote's words must appear in order with no
    inserted or missing text. Anything else is not the source.
    """
    exact = source.find(quote)
    if exact >= 0:
        return exact, exact + len(quote)
    words = quote.split()
    if not words:
        return None
    pattern = r"\s+".join(re.escape(word) for word in words)
    match = re.search(pattern, source)
    return (match.start(), match.end()) if match else None


def splice(source: str, quote: str) -> tuple[int, int, str] | None:
    """Verify the model's phrase, then take the stored bytes between its ends.

    Returns `(start, end, verified)` where `source[start:end]` is the quote the
    caller is given. `verified` distinguishes an exact copy from one that only
    matches after whitespace normalisation.
    """
    check = verify_quote(source, quote)
    if not check.ok:
        return None
    span = locate(source, quote)
    if span is None:
        return None
    return span[0], span[1], check.reason


def abstain(reason: str, *, passages: tuple[Hit, ...] = (), prompt_chars: int = 0,
            elapsed_s: float = 0.0, model_raw: str = "",
            nearest: Hit | None = None, floor: float | None = None) -> Answer:
    detail = ABSTAIN_TEXT.get(reason, ABSTAIN_NOTE)
    return Answer(
        status="abstain",
        answer=f"{detail} {ABSTAIN_NOTE}",
        reason=reason,
        passages=passages,
        prompt_chars=prompt_chars,
        elapsed_s=elapsed_s,
        model_raw=model_raw,
        nearest=nearest,
        floor=floor,
    )


def nearest_below_floor(conn: sqlite3.Connection, question: str,
                        embedder: Embedder | None, *,
                        matter: sqlite3.Connection | None = None,
                        max_chars: int = MAX_PASSAGE_CHARS) -> Hit | None:
    """The best candidate the relevance floor rejected, for explaining an abstain.

    The same retrieval runs again with the floor at zero and keeps the top hit.
    It cannot admit anything: the caller only reports this passage, it never
    offers it as an answer. Costs one embedding call (~50 ms warm), and only on
    an abstain.
    """
    if embedder is None:
        return None
    try:
        hits = retrieve_sources(conn, question, embedder, matter=matter, top_k=1,
                                min_cosine=0.0, max_chars=max_chars)
    except Exception:  # noqa: BLE001 - an explanation must never fail the request
        return None
    return hits[0] if hits else None


def retrieve_sources(conn: sqlite3.Connection, question: str,
                     embedder: Embedder | None, *,
                     matter: sqlite3.Connection | None = None,
                     top_k: int = DEFAULT_TOP_K,
                     min_cosine: float = MIN_COSINE,
                     rerank: Reranker | None = None,
                     min_rerank: float | None = None,
                     rerank_order: bool = False,
                     max_chars: int = MAX_PASSAGE_CHARS) -> list[Hit]:
    """Search public law and, when scoped, this matter, then fuse the results.

    Each store is searched on its own connection. `source` is stamped on every
    hit before merging, so the answer can say which side of the wall a passage
    came from, and a chunk id from another matter is simply not among the
    passages the model was shown. Merging is by fused score, with the source and
    chunk id breaking ties so the order is deterministic.
    """
    sources: list[tuple[str, sqlite3.Connection]] = [("corpus", conn)]
    if matter is not None:
        sources.append(("matter", matter))
    merged: list[Hit] = []
    for label, source in sources:
        for hit in search(source, question, embedder, top_k=top_k,
                          min_cosine=min_cosine, max_chars=max_chars,
                          rerank=rerank, min_rerank=min_rerank,
                          rerank_order=rerank_order):
            merged.append(replace(hit, source=label))
    merged.sort(key=lambda hit: (-hit.score, hit.source, hit.chunk_id))
    return merged[:top_k]


def ask(conn: sqlite3.Connection, question: str, embedder: Embedder | None,
        locate_quote: Locator, *, top_k: int = DEFAULT_TOP_K,
        min_cosine: float = MIN_COSINE,
        rerank: Reranker | None = None,
        min_rerank: float | None = None,
        rerank_order: bool = False,
        max_chars: int = MAX_PASSAGE_CHARS,
        client: Any | None = None,
        matter: sqlite3.Connection | None = None) -> Answer:
    """Retrieve, locate, splice, verify — or abstain. Never generate prose.

    Admission is strict: a passage must clear `min_cosine` (`MIN_COSINE`) or the
    question is treated as unanswerable. There is no second, weaker band: a
    measured weak-match fallback surfaced eleven off-topic questions for every
    one answerable question it recovered, so it was removed rather than shipped
    as a state the UI would have to explain.

    `rerank` is the optional cross-encoder; it reorders the fused candidates and
    the answer is only formed from what it kept.

    `matter` adds one client matter's decrypted database to the search. Its
    passages are labelled `source: matter`; the corpus stays available, so a
    question can be answered from public law or from the client's documents, and
    the citation says which.

    If `client` is provided, each retrieved passage is judged by qwen3:4b: only
    passages the model agrees answer the question are shown. This removes the
    near-miss failures where the corpus shares vocabulary but cannot answer the
    question (all nine on the golden set, see README), at the cost of three
    answerable questions whose retrieved clause is only part of the right, and
    one extra model call per passage (~4.6 s for three, warm).
    """
    started = time.monotonic()
    question = question.strip()
    if not question:
        return abstain("no-passages")

    hits = retrieve_sources(conn, question, embedder, matter=matter, top_k=top_k,
                            min_cosine=min_cosine, rerank=rerank,
                            min_rerank=min_rerank, rerank_order=rerank_order,
                            max_chars=max_chars)
    if not hits:
        return abstain(
            "no-passages",
            nearest=nearest_below_floor(conn, question, embedder, matter=matter,
                                        max_chars=max_chars),
            floor=min_cosine,
            elapsed_s=round(time.monotonic() - started, 2),
        )

    # Judge each passage: does it truly answer the question?
    if client is not None:
        hits = [h for h in hits if judge_passage(question, h, client)][:3]

    if not hits:
        return abstain("no-passages", floor=min_cosine,
                       elapsed_s=round(time.monotonic() - started, 2))

    prompt, used = build_prompt(question, hits)
    raw = strip_reasoning(locate_quote(prompt))

    def elapsed() -> float:
        return round(time.monotonic() - started, 2)

    obj = json_object(raw)
    if obj is None:
        return abstain("unparseable", passages=tuple(used), prompt_chars=len(prompt),
                       elapsed_s=elapsed(), model_raw=raw)

    cited = chunk_id(obj.get("chunk_id"))
    quote = obj.get("quote")
    if cited is None or not isinstance(quote, str) or not quote.strip():
        return abstain("model-abstained", passages=tuple(used), prompt_chars=len(prompt),
                       elapsed_s=elapsed(), model_raw=raw)

    hit = next((h for h in used if h.chunk_id == cited), None)
    if hit is None:
        return abstain("unknown-locator", passages=tuple(used), prompt_chars=len(prompt),
                       elapsed_s=elapsed(), model_raw=raw)

    span = splice(hit.text, quote.strip())
    if span is None:
        return abstain("unverified", passages=tuple(used), prompt_chars=len(prompt),
                       elapsed_s=elapsed(), model_raw=raw)

    start, end, verified = span
    stored = hit.text[start:end]
    if len(stored) < MIN_QUOTE_CHARS:
        return abstain("quote-too-short", passages=tuple(used), prompt_chars=len(prompt),
                       elapsed_s=elapsed(), model_raw=raw)
    if len(stored) > MAX_QUOTE_CHARS:
        return abstain("unverified", passages=tuple(used), prompt_chars=len(prompt),
                       elapsed_s=elapsed(), model_raw=raw)

    citation = canonical_citation(hit.citation, hit.section, hit.subsection)
    return Answer(
        status="answered",
        answer=f"\u201c{' '.join(stored.split())}\u201d\n\n\u2014 {citation}",
        citations=(
            Citation(
                chunk_id=hit.chunk_id,
                citation=citation,
                quote=stored,
                display=" ".join(stored.split()),
                char_start=hit.char_start + start,
                char_end=hit.char_start + end,
                verified=verified,
                source=hit.source,
            ),
        ),
        passages=tuple(used),
        prompt_chars=len(prompt),
        elapsed_s=elapsed(),
        model_raw=raw,
    )


def show(answer: Answer) -> str:
    lines = [f"status: {answer.status}"]
    if answer.reason:
        lines.append(f"reason: {answer.reason}")
    lines.append(f"passages shown: {len(answer.passages)}  "
                 f"prompt: {answer.prompt_chars} chars  "
                 f"elapsed: {answer.elapsed_s}s")
    for hit in answer.passages:
        lines.append(f"  - [{hit.chunk_id}] {hit.citation}, {where(hit)} "
                     f"(cos {hit.cosine:.3f}, {len(hit.text)} chars)")
    if answer.model_raw:
        lines.append(f"model: {answer.model_raw.strip()}")
    lines.append("")
    lines.append(answer.answer)
    for c in answer.citations:
        lines.append(f"\nchars {c.char_start}\u2013{c.char_end}  [{c.chunk_id}]  "
                     f"verified={c.verified}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="/v1/ask from the terminal (local model)")
    ap.add_argument("question", nargs="+")
    ap.add_argument("--db", default=None, help="default: <root>/corpus/corpus.db")
    ap.add_argument("--top", type=int, default=DEFAULT_TOP_K)
    ap.add_argument("--min-cosine", type=float, default=MIN_COSINE)
    ap.add_argument("--chars", type=int, default=MAX_PASSAGE_CHARS)
    ap.add_argument("--json", action="store_true", help="print the API response body")
    args = ap.parse_args(argv)

    from . import db

    cfg = Config.load()
    client = Ollama(cfg)
    conn = db.init(args.db or cfg.corpus_db)
    try:
        question = " ".join(args.question)
        answer = ask(
            conn,
            question,
            client.embed,
            lambda prompt: client.chat(
                [{"role": "user", "content": prompt}],
                json_mode=True,
                num_predict=ASK_NUM_PREDICT,
                think=False,
            ).content,
            top_k=args.top,
            min_cosine=args.min_cosine,
            max_chars=args.chars,
        )
        if args.json:
            print(json.dumps(answer.as_dict(), indent=2, ensure_ascii=False))
        else:
            print(f"question: {question}\n")
            print(show(answer))
        return 0
    finally:
        conn.close()


if __name__ == "__main__":
    sys.exit(main())
