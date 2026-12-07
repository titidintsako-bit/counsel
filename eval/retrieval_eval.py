#!/usr/bin/env python3
"""Retrieval evaluation: score `search()` against the golden set.

The bake-off in `bakeoff.py` measures models with the context handed to them, so
it says nothing about whether the right passage is ever found. This does: it runs
the real hybrid retrieval over `golden.jsonl` and reports

  recall@1 / @3 / @10   fraction of answerable questions whose expected section
                        appears in the top k (section level)
  chunk recall@3        the same at subsection level, over the rows that name
                        the exact chunk that answers them
  MRR                   mean of 1/rank of the first correct section, 0 if absent
  abstain accuracy      fraction of off-topic questions that returned nothing
  near-miss accuracy    the same for questions whose words occur in the corpus
                        but which it cannot answer
  confident false       negatives answered above MIN_COSINE: the dangerous class

Rows are split into dev and holdout by a hash of their id, so thresholds can be
tuned on one half and checked on the other without hand-maintaining two files.
Every rate is reported with a percentile bootstrap interval: with ~60 questions
one question is 1.5 points, and a change smaller than the interval is noise.

    python eval/retrieval_eval.py                    # summary
    python eval/retrieval_eval.py --verbose          # one line per question
    python eval/retrieval_eval.py --split holdout    # only that split
    python eval/retrieval_eval.py --floor 0.60       # strict answering
    python eval/retrieval_eval.py --json out.json    # full detail, for diffing
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "api"))

from counsel import db  # noqa: E402
from counsel.config import Config  # noqa: E402
from counsel.ollama import Ollama  # noqa: E402
from counsel.retrieve import MIN_COSINE, search  # noqa: E402

DEFAULT_GOLDEN = HERE / "golden.jsonl"
MAX_K = 10
NEGATIVE_KINDS = ("abstain", "near_miss")


def load_golden(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        raise SystemExit(f"{path}: no questions")
    return rows


def split_of(row_id: str) -> str:
    """Stable dev/holdout split: no field to maintain, no reshuffling per run."""
    digest = hashlib.sha1(row_id.encode()).hexdigest()
    return "dev" if int(digest[:2], 16) % 2 == 0 else "holdout"


def first_rank(values: list[str | None], expected: set[str]) -> int | None:
    for i, value in enumerate(values, start=1):
        if value in expected:
            return i
    return None


def evaluate(rows: list[dict], conn, embedder, *, floor: float,
             reranker=None, min_rerank: float | None = None,
             rerank_pool: int = 20, rerank_order: bool = False,
             client=None, judge_batch: bool = False) -> list[dict]:
    results = []
    judge_s = 0.0
    for row in rows:
        hits = search(conn, row["question"], embedder, top_k=MAX_K,
                      min_cosine=floor, rerank=reranker,
                      min_rerank=min_rerank if reranker else None,
                      rerank_pool=rerank_pool, rerank_order=rerank_order)
        # The judged variant mirrors production: at most three passages are
        # shown, so only those three are judged. recall@1/@3 are unaffected by
        # the cut (they already look only at the first three); recall@10 is.
        judged: list[bool] = []
        if client is not None:
            from counsel.ask import judge_passage, judge_passages

            hits = hits[:3]
            started = time.monotonic()
            if judge_batch:
                judged = judge_passages(row["question"], hits, client)
            else:
                judged = [judge_passage(row["question"], h, client) for h in hits]
            judge_s = round(time.monotonic() - started, 2)
        filtered_hits = [h for h, j in zip(hits, judged) if j]
        # Keep the verdicts aligned with the passages that survived, so a row
        # can be read back without guessing which hit each verdict belonged to.
        filtered_judged = [j for j in judged if j]
        expected = set(row.get("expect") or [])
        sections = [h.section for h in filtered_hits]
        ids = [h.chunk_id for h in filtered_hits]
        best = max((h.cosine for h in filtered_hits), default=0.0)
        best_rerank = max((h.rerank for h in filtered_hits if h.rerank is not None),
                          default=None)
        if not filtered_hits:
            band = "none"
        elif best == 0.0:
            band = "citation"  # named section: cosine is 0 by construction
        else:
            band = "passages"
        results.append({
            "id": row["id"],
            "kind": row["kind"],
            "split": split_of(row["id"]),
            "question": row["question"],
            "expect": sorted(expected),
            "expect_chunk": row.get("chunk"),
            "returned": sections,
            "returned_chunks": ids,
            "cosines": [round(h.cosine, 3) for h in filtered_hits],
            "rerank_scores": [h.rerank for h in filtered_hits],
            "best_rerank": best_rerank,
            "band": band,
            "rank": first_rank(sections, expected) if expected else None,
            "chunk_rank": first_rank(ids, {row["chunk"]}) if row.get("chunk") else None,
            "returned_any": bool(filtered_hits),
            "judged": filtered_judged,
            "judge_total": len(judged),
            "judge_s": judge_s,
        })
    return results


def bootstrap(values: list[float], *, seed: int = 0,
              iters: int = 4000) -> tuple[float, float]:
    """95% percentile bootstrap interval for the mean of per-row values."""
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choice(values) for _ in range(n)) / n
                   for _ in range(iters))
    return means[int(0.025 * iters)], means[int(0.975 * iters) - 1]


def metrics(results: list[dict]) -> dict:
    answers = [r for r in results if r["kind"] == "answer"]
    negatives = [r for r in results if r["kind"] in NEGATIVE_KINDS]

    def rate(rows: list[dict], predicate) -> list[float]:
        return [1.0 if predicate(r) else 0.0 for r in rows]

    ranked = [r["rank"] for r in answers]
    reciprocal = [1.0 / r if r else 0.0 for r in ranked]
    chunked = [r for r in answers if r["expect_chunk"]]
    chunk_hits = [1.0 if r["chunk_rank"] and r["chunk_rank"] <= 3 else 0.0
                  for r in chunked]

    out = {
        "answerable": len(answers),
        "negatives": len(negatives),
        "recall@1": sum(1 for r in ranked if r and r <= 1) / len(answers) if answers else 0.0,
        "recall@3": sum(1 for r in ranked if r and r <= 3) / len(answers) if answers else 0.0,
        f"recall@{MAX_K}": sum(1 for r in ranked if r) / len(answers) if answers else 0.0,
        "mrr": sum(reciprocal) / len(answers) if answers else 0.0,
        "chunk_cases": len(chunked),
        "chunk_recall@3": sum(chunk_hits) / len(chunked) if chunked else 0.0,
    }
    for kind in NEGATIVE_KINDS:
        subset = [r for r in results if r["kind"] == kind]
        if subset:
            out[f"{kind}_accuracy"] = (
                sum(1 for r in subset if not r["returned_any"]) / len(subset))
    out["confident_false"] = sum(1 for r in negatives if r["band"] != "none")
    out["silent"] = sum(1 for r in negatives if r["band"] == "none")

    out["ci"] = {
        "recall@3": bootstrap(rate(answers, lambda r: bool(r["rank"]) and r["rank"] <= 3)),
        "mrr": bootstrap(reciprocal),
        "chunk_recall@3": bootstrap(chunk_hits),
        "abstain_accuracy": bootstrap(rate(
            [r for r in results if r["kind"] == "abstain"],
            lambda r: not r["returned_any"])),
        "near_miss_accuracy": bootstrap(rate(
            [r for r in results if r["kind"] == "near_miss"],
            lambda r: not r["returned_any"])),
        "confident_false_rate": bootstrap(rate(
            negatives, lambda r: r["band"] != "none")),
    }

    out["reranked"] = any(r["best_rerank"] is not None for r in results)
    judged_total = sum(r["judge_total"] for r in results)
    if judged_total:
        # One call judges all of a row's passages, so the timing is per row.
        timed = [r["judge_s"] for r in results if r["judge_total"]]
        out["judge"] = {
            "passages": judged_total,
            "accepted": sum(len(r["judged"]) for r in results),
            "calls": len(timed),
            "seconds": round(sum(timed), 1),
            "mean_s": round(sum(timed) / len(timed), 2) if timed else 0.0,
        }
    out["bands"] = {
        "passages": sum(1 for r in answers if r["band"] != "none"),
        "none": sum(1 for r in answers if r["band"] == "none"),
    }
    out["by_split"] = {
        split: {
            "answerable": len([r for r in results
                               if r["split"] == split and r["kind"] == "answer"]),
            "recall@3": round(_recall_at([r for r in results if r["split"] == split
                                          and r["kind"] == "answer"], 3), 3),
            "confident_false": sum(
                1 for r in results if r["split"] == split
                and r["kind"] in NEGATIVE_KINDS
                and r["band"] != "none"),
        }
        for split in ("dev", "holdout")
    }
    return out


def _recall_at(rows: list[dict], k: int) -> float:
    if not rows:
        return 0.0
    return sum(1 for r in rows if r["rank"] and r["rank"] <= k) / len(rows)


def print_report(results: list[dict], summary: dict, *, verbose: bool) -> None:
    if verbose:
        for r in results:
            head = f"{r['id']:<4}{r['split'][:3]} {r['kind']:<9} [{r['band']:<8}]"
            if r["kind"] in NEGATIVE_KINDS:
                mark = "OK  " if not r["returned_any"] else "FALSE"
                print(f"{mark} {head} returned={r['returned'][:3]}  {r['question']}")
            elif r["rank"]:
                extra = f" chunk@{r['chunk_rank']}" if r["expect_chunk"] else ""
                print(f"HIT   {head} @{r['rank']:<2}{extra:<10} want={r['expect']} "
                      f"got={r['returned'][:3]}  {r['question']}")
            else:
                print(f"MISS  {head} want={r['expect']} "
                      f"got={r['returned'][:3]}  {r['question']}")
        print()

    ci = summary["ci"]
    print(f"answerable {summary['answerable']}   negatives {summary['negatives']} "
          f"(off-topic + near-miss)   reranked={summary['reranked']}")
    print(f"{'metric':<22}{'value':>7}   95% interval")
    for name in ("recall@1", "recall@3", f"recall@{MAX_K}", "mrr"):
        print(f"{name:<22}{summary[name]:>7.3f}")
    lo, hi = ci["recall@3"]
    print(f"{'  recall@3 ci':<22}{'':>7}   [{lo:.3f}, {hi:.3f}]")
    lo, hi = ci["mrr"]
    print(f"{'  mrr ci':<22}{'':>7}   [{lo:.3f}, {hi:.3f}]")
    print(f"{'chunk recall@3':<22}{summary['chunk_recall@3']:>7.3f}   "
          f"({summary['chunk_cases']} rows)")
    lo, hi = ci["chunk_recall@3"]
    print(f"{'  chunk@3 ci':<22}{'':>7}   [{lo:.3f}, {hi:.3f}]")
    for kind in NEGATIVE_KINDS:
        key = f"{kind}_accuracy"
        if key in summary:
            lo, hi = ci[key]
            print(f"{key:<22}{summary[key]:>7.3f}   [{lo:.3f}, {hi:.3f}]")
    lo, hi = ci["confident_false_rate"]
    print(f"{'confident false':<22}{summary['confident_false']:>7}   "
          f"rate {lo:.3f}-{hi:.3f} (of {summary['negatives']})")
    print(f"{'silent':<22}{summary['silent']:>7}   (returned nothing)")
    judge = summary.get("judge")
    if judge:
        print(f"{'judge':<22}{judge['accepted']:>7}   accepted of {judge['passages']} "
              f"passages, {judge['calls']} calls, {judge['mean_s']:.2f} s/row "
              f"({judge['seconds']:.0f} s)")
    bands = summary["bands"]
    print(f"\nanswerable answered by retrieval: {bands['passages']}  "
          f"nothing {bands['none']}")
    dev, hold = summary["by_split"]["dev"], summary["by_split"]["holdout"]
    print(f"split: dev {dev['answerable']} q, recall@3 {dev['recall@3']:.3f}, "
          f"confident false {dev['confident_false']}   |   "
          f"holdout {hold['answerable']} q, recall@3 {hold['recall@3']:.3f}, "
          f"confident false {hold['confident_false']}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score retrieval against the golden set")
    ap.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    ap.add_argument("--db", default=None, help="default: <root>/corpus/corpus.db")
    ap.add_argument("--floor", type=float, default=MIN_COSINE,
                    help=f"cosine admission floor (default {MIN_COSINE})")
    ap.add_argument("--rerank", dest="rerank", action="store_true", default=True,
                    help="cross-encoder rerank the fused candidates (default)")
    ap.add_argument("--no-rerank", dest="rerank", action="store_false")
    ap.add_argument("--min-rerank", type=float, default=None,
                    help="drop passages the cross-encoder scores below this")
    ap.add_argument("--rerank-pool", type=int, default=20)
    ap.add_argument("--rerank-order", action="store_true",
                    help="let the cross-encoder decide the order (measured worse)")
    ap.add_argument("--judge", action="store_true",
                    help="have qwen3:4b vet each of the top three passages")
    ap.add_argument("--judge-batch", action="store_true",
                    help="judge all three in one call (measured 2.2x slower)")
    ap.add_argument("--split", choices=("all", "dev", "holdout"), default="all")
    ap.add_argument("--verbose", action="store_true", help="one line per question")
    ap.add_argument("--json", type=Path, default=None, help="write full detail here")
    args = ap.parse_args(argv)

    cfg = Config.load()
    client = Ollama(cfg)
    reranker = None
    if args.rerank:
        from counsel.rerank import RerankerUnavailable, build

        try:
            reranker = build(cfg.reranker, threads=cfg.num_thread)
        except RerankerUnavailable as exc:
            print(f"reranker unavailable: {exc}\nRun with --no-rerank.",
                  file=sys.stderr)
            return 2

    conn = db.init(args.db or cfg.corpus_db)
    try:
        rows = [r for r in load_golden(args.golden)
                if args.split == "all" or split_of(r["id"]) == args.split]
        results = evaluate(rows, conn, client.embed, floor=args.floor,
                           reranker=reranker, min_rerank=args.min_rerank,
                           rerank_pool=args.rerank_pool,
                           rerank_order=args.rerank_order,
                           client=client if args.judge else None,
                           judge_batch=args.judge_batch)
    finally:
        conn.close()

    summary = metrics(results)
    print_report(results, summary, verbose=args.verbose)

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({
            "floor": args.floor,
            "min_cosine": MIN_COSINE,
            "min_rerank": args.min_rerank,
            "reranked": reranker is not None,
            "split": args.split,
            "judge_batch": args.judge_batch,
            "summary": summary,
            "results": results,
        }, indent=2, ensure_ascii=False) + "\n")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
