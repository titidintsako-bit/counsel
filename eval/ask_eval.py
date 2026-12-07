#!/usr/bin/env python3
"""End-to-end answer evaluation: score `ask()` over the golden set.

`retrieval_eval.py` asks whether the right section is *found*. This asks what the
pipeline then *does* with it, which is the only thing a user ever sees:

  answerable (kind=answer)
    correct      answered, and the cited section is the expected one
    wrong        answered, and it is not          <- confident false answer
    abstained    returned no citation at all

  negatives (kind=abstain, kind=near_miss)
    refused      abstained                        <- the behaviour we want
    false        answered                        <- confident false answer

Abstains are also broken down by reason. `no-passages` (retrieval found
nothing), `model-abstained` (the locator declined) and `unverified` (the quote
was not in the passage) are three different failures with three different
fixes, and one combined "abstain" rate hides which one is happening.

A correct answer is graded at section level, because that is what the golden set
maps a question to; the 17 rows that also name an exact subsection are scored
separately as `chunk`. Rates carry a percentile bootstrap interval and the same
dev/holdout split as `retrieval_eval.py`, so the two reports read together.

    python eval/ask_eval.py                  # summary
    python eval/ask_eval.py --verbose        # one line per question
    python eval/ask_eval.py --judge          # with the passage judge on
    python eval/ask_eval.py --limit 5        # smoke test
    python eval/ask_eval.py --json out.json  # full detail, for diffing
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "api"))

from counsel import db  # noqa: E402
from counsel.ask import ASK_NUM_PREDICT, ask  # noqa: E402
from counsel.config import Config  # noqa: E402
from counsel.ollama import Ollama  # noqa: E402
from counsel.retrieve import MIN_COSINE  # noqa: E402
from retrieval_eval import (  # noqa: E402
    DEFAULT_GOLDEN,
    bootstrap,
    load_golden,
    split_of,
)

NEGATIVE_KINDS = ("abstain", "near_miss")
KINDS = ("answer",) + NEGATIVE_KINDS


def section_of(chunk_id: str) -> str | None:
    """`sa-constitution-1996:s35(1)` -> `35`; None for a matter chunk (`doc:p3`)."""
    tail = chunk_id.split(":")[-1]
    if not tail.startswith("s"):
        return None
    return tail[1:].split("(")[0]


def classify(row: dict, answer, expected: set[str]) -> str:
    """One of correct | wrong | abstained | refused | false."""
    if row["kind"] != "answer":
        return "refused" if answer.status != "answered" else "false"
    if answer.status != "answered":
        return "abstained"
    cited = {section_of(c.chunk_id) for c in answer.citations}
    return "correct" if cited & expected else "wrong"


def evaluate(rows: list[dict], conn, embedder, locate_quote, *, floor: float,
             judge_client=None) -> list[dict]:
    results = []
    for row in rows:
        expected = set(row.get("expect") or [])
        started = time.monotonic()
        answer = ask(conn, row["question"], embedder, locate_quote,
                     min_cosine=floor, client=judge_client)
        elapsed = round(time.monotonic() - started, 1)
        cited = [c.chunk_id for c in answer.citations]
        results.append({
            "id": row["id"],
            "kind": row["kind"],
            "split": split_of(row["id"]),
            "question": row["question"],
            "expect": sorted(expected),
            "expect_chunk": row.get("chunk"),
            "status": answer.status,
            "outcome": classify(row, answer, expected),
            "reason": answer.reason,
            "cited_sections": [section_of(cid) for cid in cited],
            "cited_chunks": cited,
            # Only meaningful on the rows that name the answering subsection.
            "chunk_hit": (row["chunk"] in cited) if row.get("chunk") else None,
            "verified": [c.verified for c in answer.citations],
            "passages_shown": [h.chunk_id for h in answer.passages],
            "prompt_chars": answer.prompt_chars,
            "elapsed_s": elapsed,
        })
    return results


def metrics(results: list[dict]) -> dict:
    answers = [r for r in results if r["kind"] == "answer"]
    negatives = [r for r in results if r["kind"] in NEGATIVE_KINDS]

    def flags(rows: list[dict], outcome: str) -> list[float]:
        return [1.0 if r["outcome"] == outcome else 0.0 for r in rows]

    def rate(rows: list[dict], outcome: str) -> float:
        return sum(flags(rows, outcome)) / len(rows) if rows else 0.0

    chunked = [r for r in answers if r["chunk_hit"] is not None]
    times = [r["elapsed_s"] for r in results]
    prompts = [r["prompt_chars"] for r in results if r["prompt_chars"]]

    out = {
        "answerable": len(answers),
        "negatives": len(negatives),
        "correct": sum(1 for r in answers if r["outcome"] == "correct"),
        "wrong": sum(1 for r in answers if r["outcome"] == "wrong"),
        "abstained": sum(1 for r in answers if r["outcome"] == "abstained"),
        "refused": sum(1 for r in negatives if r["outcome"] == "refused"),
        "false": sum(1 for r in negatives if r["outcome"] == "false"),
        "correct_rate": rate(answers, "correct"),
        "wrong_rate": rate(answers, "wrong"),
        "abstained_rate": rate(answers, "abstained"),
        "refused_rate": rate(negatives, "refused"),
        "false_rate": rate(negatives, "false"),
        "chunk_cases": len(chunked),
        "chunk_correct": sum(1 for r in chunked if r["chunk_hit"]),
        "chunk_rate": (sum(1 for r in chunked if r["chunk_hit"]) / len(chunked)
                       if chunked else 0.0),
        "answered": sum(1 for r in results if r["status"] == "answered"),
        "verbatim": sum(1 for r in results for v in r["verified"] if v == "verbatim"),
        "whitespace_only": sum(1 for r in results for v in r["verified"]
                               if v == "whitespace_only"),
        "reasons": dict(Counter(r["reason"] for r in results if r["reason"])),
        "reasons_by_kind": {
            kind: dict(Counter(r["reason"] for r in results
                               if r["kind"] == kind and r["reason"]))
            for kind in KINDS
        },
        "latency": {
            "mean": round(statistics.fmean(times), 1) if times else 0.0,
            "median": round(statistics.median(times), 1) if times else 0.0,
            "max": round(max(times), 1) if times else 0.0,
            "total_s": round(sum(times)),
        },
        "prompt_chars": round(statistics.fmean(prompts)) if prompts else 0,
    }
    out["ci"] = {
        "correct_rate": bootstrap(flags(answers, "correct")),
        "wrong_rate": bootstrap(flags(answers, "wrong")),
        "abstained_rate": bootstrap(flags(answers, "abstained")),
        "refused_rate": bootstrap(flags(negatives, "refused")),
        "false_rate": bootstrap(flags(negatives, "false")),
        "chunk_rate": bootstrap([1.0 if r["chunk_hit"] else 0.0 for r in chunked]),
    }
    out["by_split"] = {
        split: {
            "answerable": len([r for r in answers if r["split"] == split]),
            "correct": len([r for r in answers
                            if r["split"] == split and r["outcome"] == "correct"]),
            "negatives": len([r for r in negatives if r["split"] == split]),
            "false": len([r for r in negatives
                          if r["split"] == split and r["outcome"] == "false"]),
        }
        for split in ("dev", "holdout")
    }
    return out


def print_report(results: list[dict], summary: dict, *, verbose: bool,
                 judged: bool, floor: float, model: str) -> None:
    if verbose:
        for r in results:
            mark = {"correct": "HIT  ", "wrong": "WRONG", "refused": "OK   ",
                    "false": "FALSE", "abstained": "EMPTY"}[r["outcome"]]
            detail = (f"cited={r['cited_sections']} want={r['expect']}"
                      if r["status"] == "answered"
                      else f"reason={r['reason']}")
            print(f"{mark} {r['id']:<4}{r['split'][:3]} {r['kind']:<9} "
                  f"{r['elapsed_s']:>5.1f}s {detail}  {r['question']}")
        print()

    print(f"policy: judge={'on' if judged else 'off'}  floor={floor:.2f}  "
          f"model={model}")
    print(f"rows {len(results)} — {summary['answerable']} answerable, "
          f"{summary['negatives']} negatives (off-topic + near-miss)\n")

    def line(label: str, count: int, rate: float, ci: tuple[float, float]) -> None:
        print(f"  {label:<24}{count:>4}{rate:>8.3f}   [{ci[0]:.3f}, {ci[1]:.3f}]")

    ci = summary["ci"]
    print(f"  {'':<24}{'n':>4}{'rate':>8}   95% interval")
    line("correct citation", summary["correct"], summary["correct_rate"],
         ci["correct_rate"])
    line("wrong section", summary["wrong"], summary["wrong_rate"],
         ci["wrong_rate"])
    line("abstained", summary["abstained"], summary["abstained_rate"],
         ci["abstained_rate"])
    print()
    line("refused", summary["refused"], summary["refused_rate"],
         ci["refused_rate"])
    line("false answer", summary["false"], summary["false_rate"],
         ci["false_rate"])
    print()
    line(f"exact chunk ({summary['chunk_cases']} rows)", summary["chunk_correct"],
         summary["chunk_rate"], ci["chunk_rate"])

    print(f"\nquotes: {summary['verbatim']} verbatim, "
          f"{summary['whitespace_only']} whitespace-only, "
          f"{summary['answered']} answers in total")
    reasons = ", ".join(f"{k} {v}" for k, v in sorted(summary["reasons"].items()))
    print(f"abstain reasons: {reasons or 'none'}")
    for kind in KINDS:
        if summary["reasons_by_kind"][kind]:
            inner = ", ".join(f"{k} {v}" for k, v
                              in sorted(summary["reasons_by_kind"][kind].items()))
            print(f"  {kind:<9} {inner}")

    load = summary["latency"]
    print(f"\nlatency: mean {load['mean']} s, median {load['median']} s, "
          f"max {load['max']} s, total {load['total_s']} s "
          f"({summary['prompt_chars']} prompt chars mean)")

    parts = []
    for split, row in summary["by_split"].items():
        rate = row["correct"] / row["answerable"] if row["answerable"] else 0.0
        parts.append(f"{split} {row['answerable']} q, correct {rate:.3f}, "
                     f"false {row['false']}")
    print("split: " + "   |   ".join(parts))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Score the whole ask pipeline against the golden set")
    ap.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    ap.add_argument("--db", default=None, help="default: <root>/corpus/corpus.db")
    ap.add_argument("--floor", type=float, default=MIN_COSINE,
                    help=f"cosine admission floor (default {MIN_COSINE})")
    ap.add_argument("--judge", action="store_true",
                    help="have the chat model vet each passage before it is shown")
    ap.add_argument("--split", choices=("all", "dev", "holdout"), default="all")
    ap.add_argument("--limit", type=int, default=None,
                    help="first N rows only (smoke test)")
    ap.add_argument("--verbose", action="store_true", help="one line per question")
    ap.add_argument("--json", type=Path, default=None, help="write full detail here")
    args = ap.parse_args(argv)

    cfg = Config.load()
    client = Ollama(cfg)

    def locate_quote(prompt: str) -> str:
        return client.chat(
            [{"role": "user", "content": prompt}],
            json_mode=True,
            num_predict=ASK_NUM_PREDICT,
            think=False,
        ).content

    conn = db.init(args.db or cfg.corpus_db)
    try:
        rows = [r for r in load_golden(args.golden)
                if args.split == "all" or split_of(r["id"]) == args.split]
        if args.limit:
            rows = rows[:args.limit]
        results = evaluate(rows, conn, client.embed, locate_quote,
                           floor=args.floor,
                           judge_client=client if args.judge else None)
    finally:
        conn.close()

    summary = metrics(results)
    print_report(results, summary, verbose=args.verbose, judged=args.judge,
                 floor=args.floor, model=cfg.chat_model)

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({
            "model": cfg.chat_model,
            "floor": args.floor,
            "judge": args.judge,
            "split": args.split,
            "summary": summary,
            "results": results,
        }, indent=2, ensure_ascii=False) + "\n")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
