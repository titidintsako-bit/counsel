"""Single source of truth for Counsel's local-only configuration.

Every network endpoint in this project must be loopback. Client material never
leaves the machine, so a remote URL is a configuration error, not a preference.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[2]
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "[::1]"})


class LocalOnlyViolation(RuntimeError):
    """Raised when a non-loopback endpoint would break the confidentiality model."""


def assert_loopback(url: str, name: str = "endpoint") -> str:
    host = urlparse(url).hostname
    if host not in LOOPBACK_HOSTS:
        raise LocalOnlyViolation(
            f"{name} must be a loopback address, got {url!r}. "
            "Counsel never sends client material off this machine."
        )
    return url


@dataclass(frozen=True)
class Config:
    root: Path = ROOT
    ollama_url: str = "http://127.0.0.1:11434"
    chat_model: str = "qwen3:4b"
    embed_model: str = "nomic-embed-text"
    reranker: str = "BAAI/bge-reranker-base"
    # Cross-encoder reranking over the fused candidates. Off by default because
    # it measured worse on this corpus: as an orderer it dropped recall@1 from
    # 0.667 to 0.515, and as a 0.15 gate it raised near-miss accuracy 0.222 ->
    # 0.889 but refused 16 of 66 answerable questions (recall@3 0.788 -> 0.606).
    # It is wired and tested; COUNSEL_RERANK=1 turns it on. See README.
    rerank: bool = False
    rerank_pool: int = 20
    # Below this cross-encoder score a passage is dropped. Calibrated on the
    # golden set: negatives score 0.0001-0.10, positives 0.25-1.0.
    min_rerank: float = 0.15
    # Reordering by cross-encoder score measured worse than fusion order
    # (recall@1 0.667 -> 0.515), so the reranker gates and fusion ranks.
    rerank_order: bool = False
    # Have the chat model vet each retrieved passage before it is shown. Costs
    # one extra model call per passage (~4.5 s warm, often 10-20 s cold), so a
    # three-passage ask adds a few seconds once the model is resident. Judging
    # all three in one call is wired but measured worse: 10.3 s a row against
    # 4.6 s for three calls, and stricter (near-miss 1.000 -> 0.889, recall@3
    # 0.742 -> 0.652, 77 of 200 passages accepted against 110). Measured on the
    # golden set with per-passage calls: near-miss 0.222 -> 1.000 and confident
    # false 9/21 -> 0/21, recall@3 0.788 -> 0.742. Off by default for the
    # latency; see README.
    judge: bool = False
    # An ask prompt is ~400-500 tokens (instructions, question, three ~450-char
    # passages), so 2048 holds it with room to spare. Measured on this CPU:
    # prompt eval runs at 23 tok/s at 2048 against 16.5 tok/s at 8192, and a
    # different num_ctx makes Ollama reload the whole 3.9 GB model (~10 s).
    num_ctx: int = 2048
    # Physical cores. Hyperthreads add no throughput here (measured 16.5 tok/s
    # at 4 threads, 17.7 at 7) and leave less CPU for the rest of the machine.
    num_thread: int = 4
    num_predict: int = 160
    temperature: float = 0.0
    # Ollama unloads a model five minutes after the last request. A cold reload
    # is ~10 s, longer than the answer itself, so keep it resident while the
    # app is in use.
    keep_alive: str = "30m"
    # The passphrase that unlocks client matter databases. There is no default:
    # without it, matter creation/opening fails closed (`MatterLocked`) rather
    # than writing a plaintext database. Set COUNSEL_MATTER_PASSPHRASE when
    # starting the API.
    matter_passphrase: str | None = field(default=None, repr=False)

    @property
    def corpus_db(self) -> Path:
        return self.root / "corpus" / "corpus.db"

    def matter_db(self, matter_id: str) -> Path:
        return self.root / "matters" / matter_id / "matter.db"

    @classmethod
    def load(cls, env: dict[str, str] | None = None) -> "Config":
        env = os.environ if env is None else env
        rerank = env.get("COUNSEL_RERANK")
        cfg = cls(
            rerank=(cls.rerank if rerank is None
                    else rerank.lower() in {"1", "true", "yes"}),
            rerank_pool=int(env.get("COUNSEL_RERANK_POOL", cls.rerank_pool)),
            min_rerank=float(env.get("COUNSEL_MIN_RERANK", cls.min_rerank)),
            rerank_order=(cls.rerank_order if env.get("COUNSEL_RERANK_ORDER") is None
                          else env["COUNSEL_RERANK_ORDER"].lower() in {"1", "true", "yes"}),
            judge=(cls.judge if env.get("COUNSEL_JUDGE") is None
                   else env["COUNSEL_JUDGE"].lower() in {"1", "true", "yes"}),
            ollama_url=env.get("COUNSEL_OLLAMA_URL", cls.ollama_url),
            chat_model=env.get("COUNSEL_CHAT_MODEL", cls.chat_model),
            embed_model=env.get("COUNSEL_EMBED_MODEL", cls.embed_model),
            num_ctx=int(env.get("COUNSEL_NUM_CTX", cls.num_ctx)),
            num_thread=int(env.get("COUNSEL_NUM_THREAD", cls.num_thread)),
            num_predict=int(env.get("COUNSEL_NUM_PREDICT", cls.num_predict)),
            keep_alive=env.get("COUNSEL_KEEP_ALIVE", cls.keep_alive),
            matter_passphrase=env.get("COUNSEL_MATTER_PASSPHRASE") or None,
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        assert_loopback(self.ollama_url, "ollama_url")
        if self.num_ctx > 32768:
            raise ValueError("num_ctx above 32768 thrash RAM on a 15 GiB CPU-only machine")

    def with_model(self, model: str) -> "Config":
        return replace(self, chat_model=model)
