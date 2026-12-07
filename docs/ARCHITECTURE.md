# Architecture

The full plan lives in the **Counsel — Offline Legal RAG Platform: Architecture
Plan** document (19 sections: measurements, stack rationale, data model,
ingestion, retrieval, answer contract, the three pillars, agent-native
integration, compliance, evaluation, milestones, risks).

This file records the decisions that are already embodied in code.

## Non-negotiables

1. **No generation of legal text.** Quotes come from `quote.slice_offsets()` on
   the stored source; `quote.verify_quote()` proves a quote exists. Measured
   reason: a 4B CPU model asked to quote s 35(1)(a) misattributed the section and
   invented wording.
2. **Loopback only.** `config.assert_loopback()` raises on any remote endpoint,
   including the model base URL. This is tested.
3. **One database per matter.** Public law in `corpus/corpus.db`, client
   material in `matters/<id>/matter.db`. Scoping is in SQL, not prompts: a
   scoped ask opens exactly one matter, and every hit records whether it came
   from the corpus or that matter. The matter file is an AES-256-GCM envelope,
   decrypted into memory for the request and never stored as plain SQLite.
4. **Cite, or abstain.** Retrieval below threshold returns "not found in the
   indexed corpus", never a guess.

## Storage choices

| Need | Choice | Why not the alternative |
|---|---|---|
| Keyword / citation search | SQLite FTS5 (BM25) | Vector-only loses exact "s 35(1)(a)" lookups |
| Semantic search | float32 blobs + NumPy cosine | FAISS/Chroma add a service or native wheel; 100k chunks ≈ 30 ms |
| Structured case data | SQLite per matter, AES-256-GCM envelope | Portable, deletable, encrypted per client; the plaintext image exists only in memory |

## Model interaction

- `think=False` on Qwen3; JSON grammar (`format: "json"`) as a rescue, not the
  default, so instruction-following is measured rather than masked.
- `num_ctx` capped at 8192: the model advertises 262k, but KV cache at that size
  does not fit in 15 GiB.
- `num_predict` capped per task; at ~3.4 tok/s a 150-token answer is ~45 s, so
  long prose is a product decision, not a prompting detail.
