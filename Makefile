PY := api/.venv/bin/python
PIP := api/.venv/bin/pip

.PHONY: venv venv-rerank test bakeoff eval-retrieval eval-ask ingest embed search ask api web-install web-dev offline clean

venv:
	python3 -m venv api/.venv
	$(PIP) install -q --upgrade pip
	$(PIP) install -q -e "api[dev]"

# Optional: the ONNX reranker (~25 MB of onnxruntime + tokenizers). Kept out of
# `venv` so a plain install stays small; reranking is off by default anyway.
venv-rerank:
	python3 -m venv api/.venv
	$(PIP) install -q --upgrade pip
	$(PIP) install -q -e "api[dev,rerank]"

test:
	$(PY) -m pytest -q api/tests

# Build corpus/corpus.db from the committed corpus text (no model, no network).
ingest:
	cd api && .venv/bin/python -m counsel.ingest

# Embed every chunk with the local model (run after ingest; the corpus rebuild
# drops the vectors). Local Ollama only.
embed:
	cd api && .venv/bin/python -m counsel.embed

# Hybrid search from the terminal:
#   make search Q="detained person rights" ARGS="--top 3"
search:
	cd api && .venv/bin/python -m counsel.retrieve "$(Q)" $(ARGS)

# Cited answer, or an abstain, from the terminal:
#   make ask Q="rights of a detained person"
ask:
	cd api && .venv/bin/python -m counsel.ask "$(Q)" $(ARGS)

# M0 bake-off: tok/s, JSON validity and quote fidelity per local model.
bakeoff:
	$(PY) eval/bakeoff.py $(ARGS)

# Retrieval golden set: recall@1/3/10, MRR and abstain accuracy.
#   make eval-retrieval VERBOSE=--verbose ARGS="--json eval/results/retrieval.json"
eval-retrieval:
	$(PY) eval/retrieval_eval.py $(VERBOSE) $(ARGS)

# Whole-pipeline evaluation: correct citation / abstain / false answer, over the
# same golden set. Needs the local model (~25 s a row).
#   make eval-ask VERBOSE=--verbose ARGS="--json eval/results/ask.json"
eval-ask:
	$(PY) eval/ask_eval.py $(VERBOSE) $(ARGS)

# Counsel API: loopback Ollama proxy the web app points at (defaults think:false).
api:
	cd api && .venv/bin/python -m uvicorn counsel.server:app --host 127.0.0.1 --port 8000

web-install:
	cd web && pnpm install

web-dev:
	cd web && pnpm exec agent-native dev --host 127.0.0.1 --port 3100

# Boot the web app in a network namespace with no internet and prove it serves.
offline:
	./scripts/offline-check.sh bash scripts/verify-offline-web.sh

clean:
	rm -rf api/.venv api/*.egg-info eval/results/*.json eval/results/*.md
