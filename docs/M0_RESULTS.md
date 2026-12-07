# M0 — local model bake-off

Measured 26 November 2026, 18:00–18:23. Intel i7-8550U (4C/8T, no GPU), 15 GiB
RAM, Ollama 0.32.15, `num_ctx` 8192, `temperature` 0, `num_predict` 200.
10 legal tasks × 4 models. Raw run data: `eval/results/*.json`, harness:
`eval/bakeoff.py`.

| Model | Tasks ok | JSON raw | JSON + grammar | Schema ok | Quote fab. | tok/s | Median latency | Abstained |
|---|---|---|---|---|---|---|---|---|
| `qwen3:4b` | **90%** | 10% | 100% | 100% | **0/5** | 3.19 | 16.7 s | yes |
| `phi3:mini` | 60% | 100% | 100% | 100% | 2/5 | 3.33 | 37.8 s | yes |
| `qwen2.5-coder:3b` | 50% | 100% | 100% | 100% | 1/5 | 3.92 | 11.3 s | yes |
| `qwen2:0.5b` | 10% | 90% | 100% | 100% | 4/5 | **21.92** | 3.1 s | **NO** |

"Quote fab." counts quotes that do not exist anywhere in the supplied source,
out of the 5 quote-bearing tasks. This is the metric that matters: a fabricated
quotation is a misconduct risk, not a quality issue.

## What the numbers say

**`qwen3:4b` is the only model safe to put legal reasoning in front of.**

- 9/10 tasks, and the single failure (`t09_citation_string`) is a formatting
  miss, not a content error.
- **Zero fabricated quotations.** All three exact quotes were byte-identical to
  the source; the fourth was a real substring of the context.
- It correctly **abstained** when asked for s 36, which was not in the context.
- It is the slowest of the three serious candidates, but not by much: 3.19 vs
  3.33 vs 3.92 tok/s is noise at this scale.

**The JSON paradox — and the reason the two JSON columns exist.**

`qwen3:4b` produced parseable JSON on only **1 of 10** raw attempts. It writes
reasoning before the object ("Okay, the user is asking…"), exactly as it did in
the manual s 35(1)(a) probe. Every one of those 9 failures parsed correctly when
retried with Ollama's JSON grammar (`format: "json"`).

So the opposite of the usual assumption holds here: **the weaker models needed
no grammar, and the better model cannot work without it.** `qwen3:4b` must run
with grammar-constrained decoding in production. That is a one-line setting, and
it is now the default contract in `counsel/ollama.py`.

**The small models are disqualified, and the fastest one most of all.**

- `qwen2:0.5b` is 7× faster (21.9 tok/s) and therefore looks tempting on a CPU
  box. It failed 9/10 tasks, **fabricated 4 of 5 quotations**, and did not
  abstain — it invented an answer for a section that was not in the context.
  Speed with invented statute text is the worst possible trade for a lawyer.
- `phi3:mini` (60%) fabricated 2/5 quotes while still looking confident, and was
  the slowest model overall (37.8 s median) because of its long preambles.
- `qwen2.5-coder:3b` (50%) never quoted the right subsection exactly; it
  "grounded" three quotes in real context text but of the wrong span.

**Speed is dominated by tokens, not parameters.** Three models of 3–4B all land
at ~3.2–3.9 tok/s. Moving from a 3B to a 4B model costs almost nothing here;
generating 200 tokens instead of 80 costs 2.5×. The correct optimisation is the
product one: quote instead of generate, and cap output length.

## Decision

| Role | Model | Setting |
|---|---|---|
| Legal generation and extraction | **`qwen3:4b`** | `format: "json"`, `think: false`, `num_predict` ≤ 200 |
| agent-native UI orchestration | **`qwen2.5-coder:3b`** | pinned via `manage-agent-engine`; returns content reliably |
| Embeddings | `nomic-embed-text` | 768-d, 50 ms warm |
| Rerank (M1) | `BAAI/bge-reranker-base` | already in the HF cache |

## agent-native interaction

`qwen3:4b` returns an **empty string** through agent-native's agent engine
(`latencyMs: 78674, response: ""`) while replying normally when called directly
with `think: false`. Qwen3 spends the whole budget on reasoning and the engine
reports no content. `qwen2.5-coder:3b` and `phi3:mini` both return content
(`"OK"`, 10.8 s and 29.6 s).

Consequence for the architecture: **the framework's chat must not be the legal
answer engine.** `qwen2.5-coder:3b` orchestrates UI actions; legal answers come
from our FastAPI `/v1/ask`, where thinking is off and the JSON grammar is
enforced. Do not put `qwen3` behind agent-native's chat until its engine exposes
a thinking toggle.

## Limitations of this result

- 10 tasks, one run per model, one fixture excerpt. Small sample: treat the
  ordering as a strong signal, not a precise score.
- The corpus text is an **evaluation fixture**, not the official statute. Quote
  fidelity is measured against the supplied source, which is what the metric is
  for, but the fixture must be replaced at ingestion (M1).
- Determinism: `temperature 0` and `seed 0` reduce but do not eliminate variance
  on this backend; rerun before changing a decision.
- Not tested: long-context behaviour (8k+ tokens of retrieved material),
  tool-calling reliability, and non-English matter documents. Afrikaans and
  isiZulu need `bge-m3`; `nomic-embed-text` is English-centric.

## Next (M1)

Ingest the real corpus and build the deterministic path, which needs no model at
all: structure-aware chunking, FTS5 + vector retrieval, and the verbatim quote
engine with byte-exact citations. The bake-off says the generator is now a known
quantity; the citation layer is where the product is won.
