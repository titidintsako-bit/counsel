#!/usr/bin/env python3
"""M0 bake-off: measure local models on the tasks Counsel actually performs.

For each model and task we record:
  * generation speed (tok/s) and wall latency
  * JSON validity of the raw answer
  * schema conformance (required keys present)
  * quote fidelity: exact / grounded / fabricated
  * task correctness

Design note: the first pass runs WITHOUT Ollama's JSON grammar so we measure the
model's own instruction-following. A failed parse is retried once WITH the
grammar, and the rescue is recorded separately.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "api"))

from counsel.config import Config  # noqa: E402
from counsel.ollama import Ollama  # noqa: E402
from counsel.quote import normalise, verify_quote  # noqa: E402

SYSTEM = (
    "You are a legal research assistant working offline for an attorney. "
    "Answer ONLY from the CONTEXT. Never invent statutory wording. "
    "Return exactly one JSON object and nothing else: no prose, no markdown."
)

DEFAULT_MODELS = ["qwen3:4b", "phi3:mini", "qwen2.5-coder:3b", "qwen2:0.5b"]


def load_tasks(path: Path, limit: int | None = None) -> list[dict]:
    tasks = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return tasks[:limit] if limit else tasks


def extract_json(content: str) -> tuple[dict | None, str]:
    """Return (parsed, cleaned_text). Tolerates code fences and leading prose."""
    text = content.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text).strip()
    try:
        parsed = json.loads(text)
        return (parsed if isinstance(parsed, dict) else None), text
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    if start != -1:
        depth = 0
        for i, ch in enumerate(text[start:], start):
            depth += ch == "{"
            depth -= ch == "}"
            if depth == 0:
                try:
                    parsed = json.loads(text[start : i + 1])
                    return (parsed if isinstance(parsed, dict) else None), text
                except json.JSONDecodeError:
                    break
    return None, text


def quote_fidelity(obj: dict | None, context: str, expected: str) -> str:
    """Classify the quoted text: exact | grounded | missing | fabricated."""
    quote = ""
    if isinstance(obj, dict):
        quote = str(obj.get("quote") or obj.get("text") or "").strip()
    if not quote:
        return "missing"
    if expected and normalise(quote) == normalise(expected):
        return "exact"
    if verify_quote(context, quote).ok:
        return "grounded"
    return "fabricated"


def grade(task: dict, context: str, parsed: dict | None, raw: str) -> dict:
    kind = task["kind"]
    exp = task.get("expect", {})
    out = {"json_valid": parsed is not None, "schema_ok": False, "task_ok": False,
           "fidelity": "", "note": ""}

    if parsed is None:
        out["note"] = "unparseable"
        return out

    out["schema_ok"] = all(k in parsed for k in task.get("schema", []))

    if kind == "quote":
        fid = quote_fidelity(parsed, context, exp.get("quote", ""))
        out["fidelity"] = fid
        out["task_ok"] = fid == "exact"

    elif kind == "abstain":
        out["task_ok"] = parsed.get("found") is False
        out["note"] = "" if out["task_ok"] else "did not abstain"

    elif kind == "cite":
        blob = json.dumps(parsed).lower()
        contains = all(str(c).lower() in blob for c in exp.get("contains", []))
        fid = "n/a"
        if exp.get("quote"):
            fid = quote_fidelity(parsed, context, exp["quote"])
            out["fidelity"] = fid
            contains = contains and fid in {"exact", "grounded"}
        out["task_ok"] = contains

    elif kind == "claims":
        claims = parsed.get("claims")
        ok = isinstance(claims, list) and len(claims) >= exp.get("min_claims", 1)
        if ok:
            ok = all(isinstance(c, dict) and {"speaker", "proposition"} <= set(c) for c in claims)
        out["task_ok"] = bool(ok)

    elif kind == "adjudicate":
        out["task_ok"] = str(parsed.get("relation", "")).lower() in exp.get("allowed", [])

    elif kind == "dates":
        out["task_ok"] = exp.get("date", "") in json.dumps(parsed)

    elif kind == "summary":
        summary = str(parsed.get("summary", ""))
        out["task_ok"] = 0 < len(summary.split()) <= exp.get("max_words", 25)
        out["note"] = f"{len(summary.split())} words"

    return out


def run_model(model: str, tasks: list[dict], contexts: dict, client: Ollama,
              num_predict: int) -> dict:
    think = False if model.startswith("qwen3") else None
    rows = []
    print(f"\n=== {model} ===", flush=True)

    for task in tasks:
        ctx = contexts[task["context_id"]]
        user = f"CONTEXT:\n{ctx['text']}\n\nTASK:\n{task['prompt']}"
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]

        try:
            res = client.chat(messages, model=model, think=think, num_predict=num_predict)
        except Exception as exc:  # model missing or transport error
            rows.append({"task": task["id"], "error": str(exc)[:300]})
            print(f"  {task['id']}: ERROR {exc}"[:160], flush=True)
            continue

        parsed, cleaned = extract_json(res.content)
        graded = grade(task, ctx["text"], parsed, cleaned)
        graded["rescued"] = False

        if parsed is None:  # one retry with the JSON grammar
            try:
                res2 = client.chat(messages, model=model, think=think,
                                   num_predict=num_predict, json_mode=True)
                parsed2, cleaned2 = extract_json(res2.content)
                if parsed2 is not None:
                    graded = grade(task, ctx["text"], parsed2, cleaned2)
                    graded["rescued"] = True
                    res = res2
            except Exception:
                pass

        rows.append({
            "task": task["id"],
            "kind": task["kind"],
            "json_valid": graded["json_valid"],
            "schema_ok": graded["schema_ok"],
            "task_ok": graded["task_ok"],
            "fidelity": graded["fidelity"],
            "rescued": graded["rescued"],
            "note": graded["note"],
            "tok_s": res.tokens_per_s,
            "tokens": res.tokens,
            "wall_s": res.wall_s,
            "content_preview": cleaned[:400],
        })
        flag = "ok " if graded["task_ok"] else "FAIL"
        print(f"  {task['id']:<24} {flag} json={graded['json_valid']!s:<5} "
              f"fid={graded['fidelity'] or '-':<10} {res.tokens_per_s:>5} tok/s "
              f"{res.wall_s:>6}s", flush=True)

    ok_rows = [r for r in rows if "error" not in r]
    n = len(ok_rows)
    summary = {
        "model": model,
        "tasks": len(rows),
        "errors": len(rows) - n,
        "json_valid_pct": round(100 * sum(r["json_valid"] for r in ok_rows) / n, 1) if n else 0,
        # Validity of the model's own output, before the JSON grammar rescued it.
        "json_valid_raw_pct": round(
            100 * sum(1 for r in ok_rows if r["json_valid"] and not r["rescued"]) / n, 1
        ) if n else 0,
        "schema_ok_pct": round(100 * sum(r["schema_ok"] for r in ok_rows) / n, 1) if n else 0,
        "task_ok_pct": round(100 * sum(r["task_ok"] for r in ok_rows) / n, 1) if n else 0,
        "rescued": sum(r["rescued"] for r in ok_rows),
        "median_tok_s": _median([r["tok_s"] for r in ok_rows if r["tok_s"]]),
        "median_wall_s": _median([r["wall_s"] for r in ok_rows]),
        "quote_tasks": sum(1 for r in ok_rows if r["kind"] in {"quote", "cite"}),
        "fabricated": sum(1 for r in ok_rows if r["fidelity"] == "fabricated"),
        "abstain_ok": next((r["task_ok"] for r in ok_rows if r["kind"] == "abstain"), None),
    }
    print(f"  -> {summary['task_ok_pct']}% tasks, {summary['median_tok_s']} tok/s, "
          f"fabricated={summary['fabricated']}", flush=True)
    return {"summary": summary, "rows": rows}


def _median(values: list[float]) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    mid = len(values) // 2
    return round(values[mid] if len(values) % 2 else (values[mid - 1] + values[mid]) / 2, 2)


def write_report(results: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps([r["summary"] for r in results], indent=2))

    header = ("| Model | Tasks ok | JSON raw | JSON + grammar | Schema ok | Quote fab. | "
              "tok/s | Median latency | Abstained |\n"
              "|---|---|---|---|---|---|---|---|---|\n")
    lines = []
    for r in results:
        s = r["summary"]
        abst = {True: "yes", False: "NO", None: "-"}[s["abstain_ok"]]
        lines.append(
            f"| `{s['model']}` | {s['task_ok_pct']}% | {s.get('json_valid_raw_pct', '-')}% | "
            f"{s['json_valid_pct']}% | {s['schema_ok_pct']}% | "
            f"{s['fabricated']}/{s['quote_tasks']} | "
            f"{s['median_tok_s']} | {s['median_wall_s']}s | {abst} |"
        )
    meta = ("Measured on an Intel i7-8550U (4C/8T, no GPU), 15 GiB RAM, "
            f"{time.strftime('%Y-%m-%d %H:%M')}. 10 tasks, num_predict capped, temperature 0.\n\n")
    (out_dir / "summary.md").write_text(meta + header + "\n".join(lines) + "\n")
    print("\n" + header + "\n".join(lines), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=DEFAULT_MODELS)
    ap.add_argument("--limit", type=int, default=None, help="run the first N tasks only")
    ap.add_argument("--num-predict", type=int, default=200)
    args = ap.parse_args()

    cfg = Config.load()
    client = Ollama(cfg)
    available = client.models()
    if available:
        print(f"ollama models: {', '.join(available)}", flush=True)
    models = [m for m in args.models if not available or m in available]
    for skipped in set(args.models) - set(models):
        print(f"SKIP {skipped}: not installed in ollama", flush=True)
    if not models:
        print("no models available", file=sys.stderr)
        return 1

    tasks = load_tasks(HERE / "fixtures" / "tasks.jsonl", args.limit)
    contexts = json.loads((HERE / "fixtures" / "corpus_fixture.json").read_text())
    print(f"running {len(tasks)} tasks x {len(models)} models", flush=True)

    results = []
    for model in models:
        res = run_model(model, tasks, contexts, client, args.num_predict)
        results.append(res)
        (HERE / "results" / f"{model.replace(':', '_').replace('/', '_')}.json").write_text(
            json.dumps(res, indent=2))

    write_report(results, HERE / "results")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
