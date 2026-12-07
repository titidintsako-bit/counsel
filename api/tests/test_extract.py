"""PDF extraction: poppler reads stdin and writes stdout, never a temp file."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from counsel import extract


def test_a_pdf_is_read_from_stdin_and_written_to_stdout(monkeypatch) -> None:
    calls: dict[str, object] = {}

    def fake_run(args, **kwargs):
        calls["args"] = args
        calls["input"] = kwargs.get("input")
        calls["check"] = kwargs.get("check")
        return SimpleNamespace(stdout=b"Clause 4\n\f12\n")

    monkeypatch.setattr(extract.subprocess, "run", fake_run)

    text = extract.pdf_bytes_to_text(b"%PDF-1.7")

    assert calls["args"] == ["pdftotext", "-layout", "-enc", "UTF-8", "-", "-"]
    assert calls["input"] == b"%PDF-1.7"
    # No path is passed, so the PDF is never opened from or written to disk.
    assert "%PDF-1.7" not in calls["args"]
    assert calls["check"] is True
    assert text == "Clause 4\n"


def test_an_empty_pdf_is_rejected() -> None:
    with pytest.raises(ValueError, match="empty"):
        extract.pdf_bytes_to_text(b"")


def test_a_pdf_over_the_memory_limit_is_rejected(monkeypatch) -> None:
    monkeypatch.setattr(extract, "MAX_PDF_BYTES", 4)
    with pytest.raises(ValueError, match="larger"):
        extract.pdf_bytes_to_text(b"%PDF-")


def test_unreadable_pdf_is_a_client_error(monkeypatch) -> None:
    def fake_run(args, **kwargs):
        raise extract.subprocess.CalledProcessError(1, args, stderr=b"bad xref")

    monkeypatch.setattr(extract.subprocess, "run", fake_run)

    with pytest.raises(ValueError, match="bad xref"):
        extract.pdf_bytes_to_text(b"%PDF-1.7")


def test_a_missing_pdftotext_is_a_runtime_error(monkeypatch) -> None:
    def fake_run(args, **kwargs):
        raise FileNotFoundError("pdftotext")

    monkeypatch.setattr(extract.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError, match="poppler"):
        extract.pdf_bytes_to_text(b"%PDF-1.7")


def test_client_pdf_text_skips_the_corpus_page_furniture_rules(monkeypatch) -> None:
    raw = b"Chapter 1: Scope\nClause 4\n\f7\nChapter 1: Scope\nClause 5\n"
    monkeypatch.setattr(
        extract.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=raw)
    )

    text = extract.pdf_bytes_to_text(b"%PDF-1.7", corpus_cleanup=False)

    assert text.count("Chapter 1: Scope") == 2
    assert "\n7\n" in text
    assert "\f" not in text


def test_a_pdf_with_no_text_is_rejected(monkeypatch) -> None:
    monkeypatch.setattr(
        extract.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=b"\f3\n")
    )

    with pytest.raises(ValueError, match="extractable"):
        extract.pdf_bytes_to_text(b"%PDF-1.7")