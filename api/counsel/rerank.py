"""Cross-encoder reranking, on the model this project already configured.

`Config.reranker` has named `BAAI/bge-reranker-base` since the first bake-off and
nothing ever loaded it. That mattered: a bi-encoder embeds question and passage
separately, so a near-miss that shares vocabulary ("marital status" for a
question about the age of marriage) clears the cosine floor. A cross-encoder
scores the pair together and can tell the difference.

No torch: the HuggingFace cache already holds the model's ONNX export, so this
runs on `onnxruntime` + `tokenizers`. The model is XLM-R base (12 layers, 768
hidden); one forward pass over ~20 passages of ~120 tokens costs a fraction of a
second on this CPU, against the ~20 s the answer itself takes.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

import numpy as np

from .retrieve import Reranker

PAD_ID = 1  # XLM-R's <pad>
PAD_TOKEN = "<pad>"


class RerankerUnavailable(RuntimeError):
    """The configured reranker cannot be loaded. Retrieval still works without it."""


def model_dir(model_id: str) -> Path:
    """The cached snapshot holding `onnx/model.onnx` for `model_id`."""
    override = os.environ.get("COUNSEL_RERANKER_DIR")
    if override:
        return Path(override).expanduser()
    slug = "models--" + model_id.replace("/", "--")
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    snapshots = hub / slug / "snapshots"
    for snapshot in sorted(snapshots.glob("*"), reverse=True):
        if (snapshot / "onnx" / "model.onnx").exists():
            return snapshot
    raise RerankerUnavailable(
        f"{model_id} has no onnx/model.onnx under {snapshots}; "
        "set COUNSEL_RERANKER_DIR to a directory that does"
    )


class CrossEncoderReranker:
    """Scores (question, passage) pairs; higher means more likely to answer it."""

    def __init__(self, model_id: str = "BAAI/bge-reranker-base", *,
                 max_length: int = 512, batch_size: int = 8,
                 threads: int | None = None) -> None:
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as exc:  # pragma: no cover - depends on the install
            raise RerankerUnavailable(
                "reranking needs the optional extra: "
                "pip install -e 'api[rerank]' (or run `make venv-rerank`)"
            ) from exc

        directory = model_dir(model_id)
        onnx_path = directory / "onnx" / "model.onnx"
        if not onnx_path.exists():  # pragma: no cover - covered by model_dir
            raise RerankerUnavailable(f"{onnx_path} does not exist")

        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=max_length)
        self.tokenizer.enable_padding(pad_id=PAD_ID, pad_token=PAD_TOKEN)

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads or max(1, (os.cpu_count() or 4) // 2)
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(onnx_path), options, providers=["CPUExecutionProvider"]
        )
        self._inputs = {i.name for i in self.session.get_inputs()}
        self.batch_size = batch_size
        self.model_id = model_id

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """One probability per passage, in the order given."""
        if not passages:
            return []
        scores: list[float] = []
        for start in range(0, len(passages), self.batch_size):
            batch = list(passages[start : start + self.batch_size])
            encoded = self.tokenizer.encode_batch([(query, text) for text in batch])
            feed = {
                "input_ids": np.array([e.ids for e in encoded], dtype=np.int64),
            }
            if "attention_mask" in self._inputs:
                feed["attention_mask"] = np.array(
                    [e.attention_mask for e in encoded], dtype=np.int64
                )
            logits = self.session.run(None, feed)[0].reshape(-1)
            scores.extend((1.0 / (1.0 + np.exp(-logits))).tolist())
        return [round(float(s), 4) for s in scores]

    def __call__(self, query: str, passages: Sequence[str]) -> list[float]:
        return self.score(query, passages)


def build(model_id: str = "BAAI/bge-reranker-base", **kwargs) -> Reranker:
    """A reranker for `search(rerank=...)`, raising `RerankerUnavailable` if absent."""
    return CrossEncoderReranker(model_id, **kwargs)
