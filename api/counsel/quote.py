"""Verbatim citation engine.

A legal quote is never generated: it is a byte-exact slice of the ingested
source. This module owns the slicing and the verification that proves a quote
is real. Everything here is deterministic and testable without a model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

_WS = re.compile(r"\s+")
_QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'})
_DASHES = str.maketrans({"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-"})


class QuoteError(ValueError):
    """The requested span does not exist in the source text."""


def normalise(text: str) -> str:
    """Collapse whitespace and typographic variants for comparison only."""
    text = text.translate(_QUOTES).translate(_DASHES)
    return _WS.sub(" ", text).strip().lower()


@dataclass(frozen=True)
class QuoteCheck:
    ok: bool
    exact: bool
    similarity: float
    reason: str  # verbatim | whitespace_only | mismatch


def slice_offsets(source: str, start: int, end: int) -> str:
    """Return the exact text for a stored citation span."""
    if start < 0 or end > len(source) or start >= end:
        raise QuoteError(f"invalid span ({start}, {end}) for source of length {len(source)}")
    return source[start:end]


def verify_quote(source: str, quote: str) -> QuoteCheck:
    """Check whether `quote` is genuinely present in `source`.

    Returns ok=True only when the quote is an exact substring (after whitespace
    normalisation, which is how PDF extraction differs from a printed page).
    Any other result means the model produced text the source does not contain.
    """
    if not quote.strip():
        return QuoteCheck(False, False, 0.0, "mismatch")
    if quote in source:
        return QuoteCheck(True, True, 1.0, "verbatim")
    if normalise(quote) and normalise(quote) in normalise(source):
        return QuoteCheck(True, False, 1.0, "whitespace_only")
    ratio = SequenceMatcher(None, normalise(quote), normalise(source)).ratio()
    # A near match is still a mismatch: legal text cannot be "close enough".
    return QuoteCheck(False, False, round(ratio, 4), "mismatch")


def canonical_citation(title: str, section: str | None = None, subsection: str | None = None,
                       page: int | None = None) -> str:
    """Build the citation string shown next to a quote."""
    parts = [title.strip()]
    if section:
        parts.append(f"s {section}" + (f"({subsection})" if subsection else ""))
    if page is not None:
        parts.append(f"p {page}")
    return ", ".join(parts)
