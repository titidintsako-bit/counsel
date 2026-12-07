"""Thin local Ollama client. The only model transport in the project."""

from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from .config import Config, assert_loopback


@dataclass
class ChatResult:
    content: str
    raw: dict[str, Any] = field(default_factory=dict)
    wall_s: float = 0.0

    @property
    def tokens(self) -> int:
        return int(self.raw.get("eval_count") or 0)

    @property
    def tokens_per_s(self) -> float:
        ns = self.raw.get("eval_duration") or 0
        return round(self.tokens / (ns / 1e9), 2) if ns and self.tokens else 0.0


class Ollama:
    def __init__(self, cfg: Config | None = None) -> None:
        self.cfg = cfg or Config.load()
        assert_loopback(self.cfg.ollama_url, "ollama_url")

    def _post(self, path: str, payload: dict[str, Any], timeout: float = 900) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{self.cfg.ollama_url}{path}",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.load(resp)

    def chat(self, messages: list[dict[str, str]], *, json_mode: bool = False,
             num_predict: int | None = None, model: str | None = None,
             think: bool | None = None, seed: int = 0) -> ChatResult:
        payload: dict[str, Any] = {
            "model": model or self.cfg.chat_model,
            "messages": messages,
            "stream": False,
            "keep_alive": self.cfg.keep_alive,
            "options": {
                "num_ctx": self.cfg.num_ctx,
                "num_thread": self.cfg.num_thread,
                "num_predict": num_predict or self.cfg.num_predict,
                "temperature": self.cfg.temperature,
                "seed": seed,
            },
        }
        if think is not None:
            payload["think"] = think
        if json_mode:
            payload["format"] = "json"
        t0 = time.time()
        out = self._post("/api/chat", payload)
        return ChatResult(
            content=(out.get("message") or {}).get("content") or "",
            raw=out,
            wall_s=round(time.time() - t0, 2),
        )

    def embed(self, text: str, model: str | None = None) -> list[float]:
        out = self._post("/api/embeddings",
                         {"model": model or self.cfg.embed_model, "prompt": text,
                          "keep_alive": self.cfg.keep_alive})
        return out.get("embedding") or []

    def models(self) -> list[str]:
        try:
            out = self._post("/api/tags", {})
        except Exception:
            return []
        return [m.get("name", "") for m in out.get("models", [])]
