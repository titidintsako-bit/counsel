# Counsel

[![CI](https://github.com/titidintsako-bit/counsel/actions/workflows/ci.yml/badge.svg)](https://github.com/titidintsako-bit/counsel/actions/workflows/ci.yml)

An offline legal research assistant for South African practitioners. Everything
runs on one machine: no cloud model, no API key, no telemetry, no client data
leaving the laptop.

**At a glance.** A local-only RAG pipeline over the South African Constitution
(685 chunks, `qwen3:4b` + `nomic-embed-text` on CPU) that either returns a
byte-exact quote from the statute or abstains.

- **It cites or refuses, it does not write.** The model returns a passage id and
a copied phrase; the server rejects an id it was not shown, verifies the phrase,
and returns the stored bytes between the matched offsets. An invented section,
an unverifiable phrase or an empty retrieval becomes an abstain with a reason.
- **Measured end to end, not just retrieval.** Over 87 golden questions the
pipeline gives the correct citation 66.7% of the time, a wrong one 25.8%, and
refuses 76.2% of the unanswerable ones — every rate with a bootstrap interval.
See [the ask-level table](#answer-evaluation-what-the-pipeline-actually-returns)
for what the failures actually are.
- **Built by measuring, including the failures.** The cross-encoder reranker, the
LLM passage judge and a weak-match recall band are all wired and off by
default, because each was measured and lost; their numbers are in this README.

```bash
make venv && make ingest && make embed   # corpus -> chunks -> vectors (local model)
make test                                # 130 tests, no model required
make ask Q="what rights does a detained person have to a lawyer"
```

![Counsel answering with a verified s 35(2) quote and the whole subsection it was cut from, then abstaining with the near miss that did not clear the floor](docs/media/ask-abstain.png)

An answer card carries the stored quote, its citation, how the phrase was verified,
the byte offsets into the source, the chunk id, how many passages were considered,
the prompt size and the latency — and can be opened to the whole subsection the
quote was cut from. The second question is out of scope, so it abstains rather
than answer from memory, and says which passage came closest. A 33-second
recording of that run is [docs/media/counsel-demo.mp4](docs/media/counsel-demo.mp4).

![A client matter answering from a PDF lease: the passphrase is held for the tab, the matter holds one document, and the verified quote is cited to the lease rather than to the Constitution](docs/media/matter-answer.png)

Client material goes one step further in: create a matter under a passphrase, add
a PDF, and the answer cites the client document instead of the statute
(`source: matter`, chunk `doc-…:p2`) while public law stays searchable in the
same turn. A 31-second recording of that flow, from an empty panel to the quoted
clause, is [docs/media/matter-demo.mp4](docs/media/matter-demo.mp4).

The design goal is **cite, or abstain**: statutory text should be retrieved and sliced byte-exact from the ingested source and verified, never generated. See `docs/ARCHITECTURE.md` for the full plan and the measurements behind it (many of those pieces are not yet wired in).

## Layout

```
api/                 Python service (FastAPI, SQLite, Ollama client)
  counsel/config.py    local-only config + loopback guard
  counsel/quote.py     verbatim quote engine and citation verifier
  counsel/db.py        schema: documents, chunks, FTS5, vectors, claims, audit
  counsel/extract.py   PDF -> text, with deterministic page-furniture cleanup
  counsel/ingest.py    section/subsection chunking -> SQLite (no model, no network)
  counsel/embed.py     chunk embeddings -> vectors table (local model)
  counsel/retrieve.py  hybrid BM25 + cosine search, with an abstain floor
  counsel/ask.py       /v1/ask: model returns a locator + phrase, server splices
  counsel/ollama.py    the only model transport (loopback only)
api/tests/           unit tests (no model required)
eval/                M0 bake-off harness + fixtures + results
corpus/              manifest, source PDFs, extracted text; corpus.db is built, not committed
matters/             one encrypted database per client matter (git-ignored)
scripts/             corpus extraction + offline-check.sh
web/                 agent-native app; `actions/ask.ts` is the chat surface's call to /v1/ask
```

## Quick start

```bash
make venv          # create api/.venv (small: no rerank dependencies)
make venv-rerank   # optional: add the ONNX cross-encoder (~25 MB) to that venv
make ingest        # corpus text -> corpus/corpus.db (no model, no network)
make embed         # chunk embeddings -> vectors table (local model, ~6 min)
make test          # 130 unit tests, no model needed
make bakeoff       # M0: tok/s, JSON validity, quote fidelity per local model
```

### Corpus

`corpus/source/` holds the government PDF, `corpus/text/` the extracted text it
was read from, and `manifest.csv` ties each document to both. Extraction is a
one-time, reproducible step — `scripts/extract-constitution.sh` (add `--fetch`
to download the PDF again) — and ingestion reads only local files:

```bash
scripts/extract-constitution.sh   # PDF -> corpus/text/*.txt
make ingest                       # text -> chunks + FTS rows in corpus/corpus.db
```

Chunking follows the statute's own structure: one chunk per numbered
subsection, or one per section where there are none, and every chunk records
the character span it occupies in the document text. `corpus.db` is a build
artifact (git-ignored) rebuilt from scratch on each `make ingest`.

### Retrieval

```bash
make embed                          # once per corpus rebuild
make search Q="arrested and detained rights"
```

Search fuses two rankings — FTS5 BM25 and cosine similarity over the stored
vectors — with reciprocal-rank fusion. BM25 ranks *inside* the admissible set;
it does not add to it. Every candidate, however it was found, must clear
`MIN_COSINE` (0.60), so an unanswerable question returns nothing rather than the
least irrelevant section. A word match on its own is not evidence: "how many
days of annual leave" shares *days* and *employer* with the labour section and
has nothing to do with it. With no embedder there is no semantic evidence to
gate on, and the FTS ranking is used as-is. Oversized chunks (s 76(1) is 2,955
characters) are returned as the best window of at most 450 characters, with
offsets that still slice the source byte-exactly.

Section numbers are unique only inside an instrument, so a citation lookup is
scoped: "section 3 of the Test Regulation" narrows to that document, and a bare
"section 3" with two documents holding one keeps each document's chunks
contiguous instead of interleaving them by ordinal (`document_id=` on `search()`
and `db.quote_chunk()` does the same programmatically).

### Retrieval evaluation

```bash
make eval-retrieval                 # summary
make eval-retrieval VERBOSE=--verbose ARGS="--json eval/results/retrieval.json"
make eval-retrieval ARGS="--rerank --rerank-order"            # cross-encoder as orderer
make eval-retrieval ARGS="--rerank --min-rerank 0.15"         # cross-encoder as gate
make eval-retrieval ARGS="--no-rerank --judge"                 # qwen3:4b vets the top 3 (~45 min)
make eval-retrieval ARGS="--no-rerank --judge --judge-batch"   # one call for all 3 (measured slower)
```

`eval/golden.jsonl` holds 66 natural questions mapped to the section that
answers them, 12 off-topic questions that must return nothing (VAT thresholds,
company registration), and 9 near-miss questions whose words occur in the
corpus but which it cannot answer (minimum age to marry, working hours).
Questions never name a section number, because the citation fast path would
bypass ranking. 17 rows also name the exact subsection chunk, so subsection
retrieval is scored separately from section retrieval.

Rates carry a percentile bootstrap interval, and rows are split into dev and
holdout by a hash of their id — with 66 questions one question is 1.5 points,
and a change smaller than the interval is noise.

Measured on the committed corpus (2026-11-30):

| policy | recall@1 | recall@3 | recall@10 | MRR | chunk@3 | abstain | near-miss | confident false |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| strict, floor on both rankers **(default)** | 0.667 | **0.788** | 0.909 | 0.739 | 0.588 | 0.833 | 0.222 | 9/21 |
| + cross-encoder as orderer | 0.515 | 0.742 | 0.924 | 0.651 | 0.471 | 0.833 | 0.222 | 9/21 |
| + cross-encoder as gate at 0.15 | 0.485 | 0.606 | 0.667 | 0.557 | 0.353 | **1.000** | **0.889** | 1/21 |
| + `qwen3:4b` judges the top 3 | 0.636 | 0.742 | 0.742¹ | 0.684 | 0.529 | **1.000** | **1.000** | **0/21** |
| + the same, all 3 judged in one call | 0.591 | 0.652 | 0.652¹ | 0.619 | 0.353 | **1.000** | 0.889 | 1/21 |

¹ A judged run only shows three passages, so recall@10 is capped at recall@3
by construction; the other rows measure what fusion found, not what is shown.

Gating BM25 on cosine removes six false answers and costs one answerable
question ("who audits how the government spends public money": every candidate
scored 0.55 or below). The weak-match band that recovered it has been **removed
from the code**, not surfaced: admitting 0.52–0.60 candidates measured 0.621
recall@1 / 0.773 recall@3, because BM25-strong, semantically weak chunks outrank
real answers through fusion (two answerable questions fall out of the top ten),
and it surfaced 11 of the 12 off-topic questions strict retrieval refused. The
retry-on-empty variant measured one recovered answerable question against
eleven surfaced negatives. Nothing in the web app read `confidence`/`notice`
anyway — `answerSchema` stripped them — so no answer could ever have reached the
UI as `confidence: low`.

Near-miss accuracy (0.222) is the real problem: 7 of 9 questions that share
vocabulary with the corpus but cannot be answered are confidently answered, at
cosines 0.61–0.68 that a floor cannot separate from real matches.

So the reranker was wired up (`counsel/rerank.py`: the configured
`BAAI/bge-reranker-base` ONNX export through `onnxruntime` + `tokenizers`, ~25 MB
of dependencies rather than torch's ~800 MB, 5.2 s to load, ~65 ms per passage).
It was measured both ways, and neither is shippable:

- **As an orderer it is worse than fusion.** recall@1 0.667 → 0.515. It prefers
a long passage that shares the question's words over the short clause that
answers it: "Does the Constitution protect the right to life?" ranks s 12
(freedom and security) above s 11 (life) at 0.856 vs 0.249. Fusion rankings
stay on; `--rerank-order` exists only to reproduce this.
- **As a gate it fixes near-misses at the cost of real answers.** At 0.15 it
abstains on 20 of 21 negatives (near-miss 0.222 → 0.889, abstain 0.833 → 1.000),
but it scores terse statutory clauses as low as it scores near-misses — the
correct labour passage (s 23, "every worker has the right to strike") scores
0.003 while a near-miss scores 0.21 — so 16 of 66 answerable questions come
back empty (recall@3 0.788 → 0.606). Every threshold from 0.05 to 0.5 loses
real answers before it has refused the negatives.

That is the model, not the plumbing: the tokenizer's pair encoding was checked
against a hand-built XLM-R sequence (`<s> q </s></s> p </s>`) and reproduces its
logits exactly, and a clear match ("Who appoints the judges?" against s 165)
scores 0.79 while an unrelated passage scores 0.0000. `bge-reranker-base` is a
web-search pair model; it rewards lexical overlap and passage length, which is
the wrong prior for one-sentence constitutional clauses. It stays wired and
**off by default** (`COUNSEL_RERANK=1`, `COUNSEL_MIN_RERANK`, `COUNSEL_RERANK_ORDER`)
and its runtime lives in the optional `rerank` extra (`make venv-rerank`), so a
plain install does not carry it.

### An LLM relevance judge, measured

The reranker's failure is a scoring problem, so the next attempt used the chat
model itself: for each of the three passages an ask would show, `qwen3:4b` is
asked whether the passage contains the answer or merely shares words with the
question. Its JSON verdict is the admission decision; a rejected passage is not
shown and cannot be cited. `--judge` runs this over the golden set, and
`COUNSEL_JUDGE=1` turns it on for `/v1/ask`.

It is the first policy that refuses all the negatives, at a recall cost whose
interval still covers the strict baseline:

- **Near-miss 0.222 → 1.000**, off-topic abstain 0.833 → 1.000, confident false
  9/21 → 0/21. All nine near-misses are refused, as are the two off-topic
  questions strict retrieval had answered (s 64/159 for the VAT question, s 122
  for the liquor licence).
- **Recall@3 0.788 → 0.742** (−0.045; bootstrap interval [0.636, 0.848], so the
  loss is inside noise) and chunk@3 0.588 → 0.529. Three answerable questions
  lose their hit, and in each the retrieved clause is a different part of the
  right than the question asks about: s 25(5)'s "reasonable legislative and
  other measures" rather than compensation (g16), s 26(1)'s access to housing
  rather than a duty to provide a house (g17), s 214(1)'s equitable division
  rather than the division itself (g58). The judge is right about the passage;
  section-level recall@3 is the coarser metric. Two losses seen without the
  heading (s 104, s 236) disappear once the clause is judged with its section
  heading, and the heading is also what refuses s 122 for the liquor question.
- **Cost: latency.** A verdict is a 12-token JSON object, ~4.5 s warm but often
  10–20 s on a cold prompt; the 200 verdicts this run needed took ~45 minutes on
  this CPU. Judging three passages before answering therefore adds roughly 40 s
  to a 25–29 s ask. Re-measured on ten rows with the model already resident, a
  call takes ~1.5 s, so the three-call cost is closer to 5 s than 40 s when the
  machine is idle; the number moves with load, which is why the interleaved
  comparison below is the one to trust.

The judge accepted 110 of the 200 passages it saw, and on answerable rows 63 of
those were the expected section — it is refusing most of what it is shown, not
rubber-stamping. It is still a 4B model: it rejects terse clauses it should
accept, and 87 questions is a small sample, so treat the ordering as a signal.

**Batching the three verdicts into one call does not pay.** It was tried, since
three calls look like three chances to pay per-call overhead. The reply is keyed
by passage label (`{"s 25(5)": true, "s 25(1)": false}`) rather than a positional
boolean array, because the array template is copied rather than filled: asked for
`{"answers": [true, false, false]}`, a one-passage prompt came back with three
entries and judged that single passage `true` where the per-passage call said
`false`; on a 200-passage golden run it accepted 47 and scored recall@3 0.530.
Label-keyed batching recovers the per-passage shape on 8 of 10 probe rows, but on
the full set it is stricter and slower than three calls:

- 77 of 200 passages accepted (110 per-passage), recall@3 0.742 → 0.652 and
  chunk@3 0.529 → 0.353. Six answerable questions lose their section (s 23, 31,
  35, 36, 49, 104) and one gains a rank (g48: 2 → 1).
- Near-miss 1.000 → 0.889: s 219 is now accepted for "what is the salary of a
  member of Parliament", which that clause is not about.
- 10.5 s per row against 4.6 s for the three separate calls, interleaved on the
  same ten rows (2.2×). Prompt eval is paid per passage either way, and the
  batched reply has to copy three labels instead of answering in five tokens.

So `ask()` keeps one call per passage, and `--judge-batch` exists only to
reproduce this.

Verdict: this is the near-miss fix that works on negatives, at a measured answer
and latency cost. It is wired, off by default, and documented here rather than
shipped on by default.

### Answer evaluation: what the pipeline actually returns

`retrieval_eval.py` asks whether the right section is *found*. A user never sees
that; they see a citation or an abstain. `eval/ask_eval.py` runs all 87 golden
questions through `ask()` — floor, fusion, the locator call, quote verification
— and scores the outcome:

```bash
make eval-ask VERBOSE=--verbose ARGS="--json eval/results/ask_strict.json"
make eval-ask ARGS="--judge"      # passage judge on, three model calls more per row
```

An answerable question is **correct** when the cited section is the expected one,
**wrong** when it cites a different section (a confident false answer), and
**abstained** when it returns no citation at all. A negative (off-topic or
near-miss) is **refused** when it abstains and **false** when it answers. Same
bootstrap interval and dev/holdout split as the retrieval table, so the two read
together.

Measured on the committed corpus with `qwen3:4b`, default policy (floor 0.60,
judge off), 2026-12-07:

| outcome | n | rate | 95% interval |
| --- | --- | --- | --- |
| answerable — **correct citation** | 44/66 | **0.667** | [0.545, 0.773] |
| answerable — wrong section | 17/66 | 0.258 | [0.152, 0.364] |
| answerable — abstained | 5/66 | 0.076 | [0.015, 0.152] |
| negative — **refused** | 16/21 | 0.762 | [0.571, 0.905] |
| negative — false answer | 5/21 | 0.238 | [0.095, 0.429] |
| exact subsection (17 rows) | 7/17 | 0.412 | [0.176, 0.647] |

dev: 40 questions, 0.725 correct, 3 false. holdout: 26 questions, 0.577 correct,
2 false. Latency 20.0 s mean, 23.5 s median, 34.1 s max over 1,739 s of model
time; 1,484 prompt characters mean (the instant `no-passages` abstains at 0.1 s
are what pull the mean below the median). Every one of the 66 answers carried a
verified quote — 34 verbatim, 32 whitespace-only, because the clause text
contains hard line breaks and a correct phrase rarely matches byte for byte.

Four numbers explain the distance from recall@3 0.788 to correctness 0.667:

- **Retrieval, not the model, causes most wrong answers.** In 12 of the 17 the
expected section was never among the three passages shown; those are the recall
failures already counted above. The other 5 are selection errors where the right
clause was in the prompt and the model cited a neighbour: g21 (culture) cited
s 31 with s 30 shown, g22 (religious schools) cited s 29 with s 31 shown, g38
(Assembly term) cited s 51 with s 49 shown, g42 (provincial lawmaking) cited
s 116 with s 104 shown, g49 (declaring an Act invalid) cited s 80 with s 172
shown.
- **7 of the 17 are adjacent clauses of the right route** — s 31 for s 30, s 49
for s 50, s 88 for s 89, s 148 for s 146, s 208 for s 206 — which a section
grader counts as wrong and a lawyer might not.
- **The guard rails hold: nothing is invented.** The 5 abstains are 1
`no-passages` (g52, the audited question discussed above), 2 `unknown-locator`
(the model named a chunk id it was not shown: g06, g23) and 2 `unverified` (the
phrase it quoted was not in the passage: g29, g59). No path returns unquoted
prose.
- **The false answers are the near-miss problem, unchanged.** 11 of the 12
off-topic questions are refused; the one that is not (x12, liquor licence,
cited s 122) and 4 of the 9 near-misses (n01 minimum age to marry → s 28, n03
appeal deadline → s 35, n06 punishment for contempt → s 177, n07 voter
registration deadline → s 74) are answered at cosines the floor cannot separate.
That is the ceiling the retrieval table reports as near-miss 0.222; the ask path
inherits it rather than adding to it.

Not measured yet: the passage judge at ask level (`--judge`). Its retrieval
behaviour is the fourth row of the table above; what it does to these five false
answers is the obvious next run.

### Client matters

Client material gets its own database per matter, encrypted at rest and read
only alongside the public corpus. The passphrase is required: without it every
matter route fails closed with `423` rather than creating a plaintext file.

```bash
export COUNSEL_MATTER_PASSPHRASE='a long phrase, held by the practitioner'
make api

# create (id optional; generated as an opaque m-... when omitted)
curl -s localhost:8000/v1/matters -H 'content-type: application/json' \
  -d '{"title":"Smith / Acme lease dispute"}'

# list matters with a passphrase on the request (the app posts one; this keeps
# it out of the URL and out of the access log)
curl -s localhost:8000/v1/matters/list -H 'content-type: application/json' \
  -d '{"passphrase":"a long phrase, held by the practitioner"}'

# ingest one client document as UTF-8 text (chunked by paragraph, embedded locally)
curl -s localhost:8000/v1/matters/<id>/documents -H 'content-type: application/json' \
  -d '{"title":"Lease, 12 June 2025","text":"..."}'

# or ingest a PDF: base64 in the body, extracted in memory
curl -s localhost:8000/v1/matters/<id>/documents -H 'content-type: application/json' \
  -d "{\"filename\":\"lease.pdf\",\"pdf\":\"$(base64 -w0 lease.pdf)\"}"

# ask scoped to that matter; public law stays available
curl -s localhost:8000/v1/ask -H 'content-type: application/json' \
  -d '{"question":"may the tenant withhold rent","matter_id":"<id>"}'

# what was opened, ingested and cited
curl -s localhost:8000/v1/matters/<id>/audit
```

Every passage and citation in the response carries `"source": "corpus"` or
`"source": "matter"`, so a quote always says which side of the wall it was read
from. Matter documents have no section numbers, so their locator is the document
title and their chunk ids are positional (`<doc>:p3`); the stored span is still
byte-exact, and `char_start`/`char_end` still slice the ingested text.

`pdf` replaces `text`: the body carries base64, the server decodes it in
memory, and `pdftotext` reads stdin and writes stdout (`- -`), so neither the
PDF nor its extracted text is ever written to a temporary file before the
matter database is sealed. A document's title is its filename without the
`.pdf` suffix (or an explicit `title` in the body): the title is what a quote
is cited to, so `Lease, 12 June 2026.pdf` is cited as `Lease, 12 June 2026`. Invalid base64, a PDF over 25 MiB, or one with no
extractable text is a `400`.

**Encryption decision.** The matter database is never written to disk as
SQLite. `counsel/matter.py` keeps the database in memory while a request is
open, then serialises it and seals the image with AES-256-GCM. The key is
scrypt (n=2**14, r=8, p=1) over the passphrase and a random 16-byte salt stored
in the file header; every save uses a fresh nonce and an atomic `0600` rename
under a `0700` directory. The file format is
`magic | salt | nonce | ciphertext`, so a copied `matter.db` is opaque without
the phrase, and there is deliberately no plaintext mode, no default key and no
recovery path. A missing or wrong phrase raises `MatterLocked` (`423` on the
API); a tampered envelope fails its authentication tag instead of opening. The
application-level envelope was chosen over SQLCipher to keep the install small
and dependency-light (only `cryptography`, a wheel) and to guarantee that a
plain SQLite file never exists under `matters/` — even briefly.

**Audit.** The `audit` table lives *inside* the encrypted matter database, and
`db.audit()` is now called on `matter.create`, every `matter.open`,
`document.ingest` (title, chunk count, SHA-256, filename) and every scoped
`ask` (question, status, abstain reason, cited chunk ids, sources).
`GET /v1/matters/<id>/audit` reads it back. Corpus-only asks have no client
database to write into, so they are not audited; give them a matter once client
material is involved.

### Asking

```bash
make ask Q="what rights does a detained person have to a lawyer"
# or the endpoint the app will call:
#   make api
#   curl -s localhost:8000/v1/ask -H 'content-type: application/json' \
#     -d '{"question":"what rights does a detained person have to a lawyer"}'
```

The model is asked for two things only: the `chunk_id` of a passage it was
shown, and a phrase copied from it. It never writes the answer. The server
rejects an id that was not in the prompt, verifies the phrase with
`quote.verify_quote`, and returns the stored bytes between the matched offsets —
so `char_start`/`char_end` in the response slice the source document exactly.
Empty retrieval, a decline, an unparseable reply, an invented section or an
unverifiable phrase all return `"status": "abstain"` with a `reason`, never
prose. Three passages of at most 450 characters each bound the prompt.

Each passage in the response carries the 450-character window the model was
shown (`text`) *and* the whole stored chunk (`full_text`), because the prompt
budget is a reason to clip what is asked, not a reason to hide the rest of the
subsection from the person checking the quote: s 35(2) answers in one clause but
runs to 1,118 characters across (a)–(f). An abstain also reports `nearest` and
`floor` — the best candidate the cosine floor rejected and the threshold it
missed — so "nothing here answers this" can be told apart from a broken search.
It is never offered as an answer.

## Web app (agent-native)

```bash
make web-install    # pnpm install (first time)
make web-dev        # http://127.0.0.1:3100
make offline        # boot it with no network at all and prove it serves
```

Configured in `web/.env`: `DATABASE_URL=pglite:./data/pglite` (local WASM
PostgreSQL), `OLLAMA_BASE_URL=http://127.0.0.1:11434`, `AUTH_DISABLED=true` for
local dev, and both telemetry opt-outs.

Pin the model with the framework's own action:

```bash
curl -X POST localhost:3100/_agent-native/actions/manage-agent-engine \
  -H 'Content-Type: application/json' \
  -d '{"action":"set","engine":"ai-sdk:ollama","model":"qwen3:4b"}'
```

The app talks to Counsel's own API on `127.0.0.1:8000`, not to Ollama directly
(`OLLAMA_BASE_URL` in `web/.env`). Start it in a second terminal:

```bash
make api      # loopback Ollama proxy; defaults think:false on /api/chat
```

That proxy exists because `@agent-native/core` gives no way to pass `think:false`
to the provider: it constructs the model with empty settings and only maps
`providerOptions` for anthropic/openai/openrouter/google. The proxy streams
bodies both ways, so tool calls and NDJSON streaming are untouched.

### The chat surface

The chat routes (`/chat` and `/chat/<id>`) render Counsel's ask surface, not the
agent engine. A turn calls the `ask` action in `web/actions/ask.ts`, which is a
transport for `POST /v1/ask` on loopback — the browser never reaches Ollama and
no model is asked to summarise the result. Each reply shows the stored quote,
its canonical citation, the verification label (`verbatim` /
`whitespace_only`), the source byte offsets, the chunk id, the prompt size and
the latency, or the abstain reason (`no-passages`, `model-abstained`,
`unparseable`, `unknown-locator`, `unverified`, `quote-too-short`).

The panel above the transcript chooses or creates an encrypted client matter
and collects its passphrase. The passphrase is held in memory for that tab,
never in `localStorage` or `sessionStorage`, and is sent with each question
alongside `matter_id`; a reload asks for it again on purpose. A selected
matter is recorded on its turns, so a reply says which matter was searched.
A selected matter also has a PDF picker: the browser base64-encodes the file,
the matter action posts it to the loopback API, and the API extracts it in
memory before sealing the matter.

Measured on this machine (i7-8550U, 4C/8T, CPU only), question to rendered
answer. Retrieval is ~0.1 s; prompt eval and generation are the whole cost:

| Path | Latency |
| --- | --- |
| Cold (model not loaded, one 3.9 GB reload) | 39.5 s |
| Warm, New question | 25.1–29.2 s |
| Warm, exact repeat (Ollama prompt cache) | 7.5–14.5 s |

A warm ask is ~450–500 prompt tokens and ~45 generated ones. On this CPU prompt
eval runs at ~23 tok/s at `num_ctx: 2048` (16.5 tok/s at 8192) and generation at
~5–7 tok/s, so the prompt is what the latency is made of: passages are two
thirds of it, which is why `MAX_PASSAGE_CHARS` is 450 rather than 700 and the
instructions are terse. `keep_alive: 30m` keeps the model resident, so a turn
five minutes after the last one does not pay the ~10 s reload. Threads make no
measurable difference above the four physical cores.

The agent engine's 7,650-token first turn never runs on this path, so the 120 s
first-stream abort does not apply; the ask path is bounded by `num_predict: 200`.

### Known issues in this version

1. **The scaffold is un-installable as generated.** `@agent-native/core@0.234.0`
   and `agentkit@0.234.0` pin `toolkit@0.234.0`, which npm never published
   (latest is `0.231.0`). All three are pinned to `0.231.0` here.
2. **`style-to-js` must be a direct devDependency** or Vite's `optimizeDeps`
   fails under pnpm's strict linking.
3. **`qwen3:4b` puts its reasoning in the reply.** The model always writes a
   ` thinking` block first — its Ollama template opens one unconditionally, with
   no `enable_thinking` variable and no `/no_think` handling. What `think`
   changes is where those tokens land: omitted or `true`, they go to the
   separate `thinking` field and `content` stays empty until the answer starts;
   `false`, they are emitted into `content` as plain text ahead of a `</think>`
   marker and the answer. Measured on a trivial prompt: `think:true` gave 648
   chars of `thinking` and the content `ok`; `think:false` gave 282 chars of
   "Hmm, the user just asked…" in `content`, and at `num_predict: 250` the same
   run finished reasoning and answered after `</think>`. So the proxy defaults
   `think: false`, cuts every `content` reply through `</think>` before the app
   sees it (streaming and non-streaming), and when no marker arrives it returns
   an explicit no-answer message instead of the reasoning. The cut applies only
   to models in `REASONING_MODELS` (`qwen3`), because a model that never thinks
   emits no marker and its answer would otherwise be replaced. Do not point the
   web app straight at `:11434`.
4. **The agent engine is still too slow for a first turn, and the chat routes
   no longer use it.** The engine aborts a model call that streams nothing for
   120 s (`FIRST_STREAM_EVENT_TIMEOUT_MS`, `@agent-native/core`, no override),
   and its first turn is ~36.5k chars (7,650 system tokens) — see
   `docs/PROMPT_BUDGET.md`. `/chat` and `/chat/<id>` therefore answer through
   `/v1/ask` (see *The chat surface*), which is 25–40 s end to end. Sidebar
   thread history is not yet rendered by that surface; older threads open the
   ask view rather than their transcript.

Model measurements and the resulting decision: `docs/M0_RESULTS.md`.

See `docs/AGENT_NATIVE_VERIFICATION.md` for the evidence behind each of these.

## Models

Local only, served by Ollama on `127.0.0.1:11434`:

| Role | Model | Notes |
|---|---|---|
| Chat | `qwen3:4b` | 2.5 GB Q4_K_M; ~23 tok/s prompt eval, ~5–7 tok/s generation on this CPU |
| Embeddings | `nomic-embed-text` | 768-d, ~50 ms warm |
| Rerank (optional) | `BAAI/bge-reranker-base` | ONNX export in the HF cache; `make venv-rerank`; off by default (measured worse, see *Retrieval evaluation*) |
| Passage judge (optional) | `qwen3:4b` | JSON yes/no per passage; `COUNSEL_JUDGE=1`; ~5 s for three, warm (see *Retrieval evaluation*) |

Any non-loopback endpoint raises `LocalOnlyViolation` at startup.

## Confidentiality

- `scripts/offline-check.sh` runs a command inside a rootless network namespace
  and fails if external DNS resolves.
- Client material lives under `matters/<id>/` and is never committed
  (`.gitignore` excludes everything but `matters/.gitkeep`).

### Not yet built

The following are planned, not present in the code:

- **Passphrase rotation and recovery.** Each matter is sealed to one phrase; a
  lost phrase means a lost matter, and there is no re-key endpoint yet. A
  rotation would decrypt and re-seal under a new key, which the envelope format
  already supports.

## Licence

MIT for the code in this repository. The South African government corpus under
`corpus/` is not covered by that licence; its provenance is in
`corpus/manifest.csv` and the distinction is recorded in [NOTICE](NOTICE).

**Not legal advice.** Output is a draft for attorney review; every citation is
verifiable against the source text.
