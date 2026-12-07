"""PDF -> text, and the cleanup that makes offsets usable.

`pdftotext -layout` keeps a statute's hanging numbers on the same line as the
text they belong to; the default reading order scatters them across pages (in
the Constitution, subsection "(1)" ends up a page away from its own sentence).

This module is the one place that turns the government PDF into the text
Counsel quotes from. It removes page furniture only:

  * form feeds (page breaks) become plain newlines;
  * a line that is nothing but a page number, at the top or bottom of a page,
    is dropped (numbers inside the body of a page are kept, so tables survive);
  * repeating running heads such as "Chapter 2: Bill of Rights" are dropped.

Nothing else is rewritten. The stored text stays a faithful, deterministic
rendering of the source, and every chunk offset points into it.

Run it as `python -m counsel.extract <pdf> <out.txt>`, or through
`scripts/extract-constitution.sh`.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

# A running head, as printed at the top of each page. The body headings are
# set in capitals ("CHAPTER 2") and have no colon, so they are not matched.
RUNNING_HEAD = re.compile(r"^(?:Chapter|Schedule)\s+\d+[A-Z]?\s*:")

# Page numbers sit at a page edge; only 1-3 digit lines there are dropped.
_BLANK_RUN = re.compile(r"\n{3,}")


def clean_layout_text(raw: str) -> str:
    """Turn `pdftotext -layout` output into the stored corpus text."""
    pages = raw.split("\f")
    counts = Counter(
        line.strip() for page in pages for line in page.splitlines() if line.strip()
    )
    out: list[str] = []
    for page in pages:
        lines = page.split("\n")
        filled = [i for i, line in enumerate(lines) if line.strip()]
        edges = set(filled[:2]) | set(filled[-2:])
        for i, line in enumerate(lines):
            stripped = line.strip()
            if not stripped:
                out.append("")
                continue
            if i in edges and stripped.isdigit() and len(stripped) <= 3:
                continue
            if counts[stripped] > 1 and RUNNING_HEAD.match(stripped):
                continue
            out.append(line.rstrip())
    text = "\n".join(out)
    return _BLANK_RUN.sub("\n\n", text).strip() + "\n"


# A client PDF arrives base64-encoded in one JSON request and never lands in a
# temporary file, so this bounds the memory a single request may use.
MAX_PDF_BYTES = 25 * 1024 * 1024


def pdf_bytes_to_text(data: bytes, *, corpus_cleanup: bool = True) -> str:
    """Turn a PDF held in memory into text, with poppler reading stdin.

    Both ends of the pipe are `-`, so neither the PDF nor its plaintext is
    written to disk at any point. `ValueError` means the PDF could not be read;
    `RuntimeError` means poppler is not installed on this machine.

    `corpus_cleanup` applies the statute-specific page-furniture rules. Client
    documents pass `False`: a contract's repeated heading or page number is
    part of its text, not something this corpus heuristic should decide.
    """
    if not data:
        raise ValueError("PDF is empty")
    if len(data) > MAX_PDF_BYTES:
        raise ValueError(f"PDF is larger than {MAX_PDF_BYTES} bytes")
    try:
        done = subprocess.run(
            ["pdftotext", "-layout", "-enc", "UTF-8", "-", "-"],
            check=True,
            input=data,
            capture_output=True,
        )
    except FileNotFoundError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("pdftotext not found; install poppler-utils") from exc
    except subprocess.CalledProcessError as exc:  # pragma: no cover
        detail = exc.stderr.decode("utf-8", "replace").strip()
        raise ValueError(f"pdftotext could not read the PDF: {detail[:300]}") from exc
    try:
        raw = done.stdout.decode("utf-8")
    except UnicodeDecodeError as exc:  # pragma: no cover - poppler emits UTF-8
        raise ValueError("pdftotext returned text that is not UTF-8") from exc
    text = (
        clean_layout_text(raw)
        if corpus_cleanup
        else raw.replace("\f", "\n").strip() + "\n"
    )
    if not text.strip():
        raise ValueError("the PDF has no extractable text")
    return text


def pdf_to_text(pdf: Path) -> str:
    """Extract a PDF file by reading it into memory. Never touches the network."""
    try:
        return pdf_bytes_to_text(pdf.read_bytes())
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Extract corpus text from a PDF")
    ap.add_argument("pdf", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args(argv)

    try:
        text = pdf_to_text(args.pdf)
    except ValueError as exc:
        print(f"{args.pdf}: {exc}", file=sys.stderr)
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(f"{args.pdf} -> {args.out} ({len(text)} chars, {text.count(chr(10))} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
