"""Counsel's local API.

Today it does one job: sit between the agent-native web app and Ollama, so the
chat engine talks to Counsel instead of straight to the model. That gives us a
single place to hold model policy the UI framework cannot express — currently
`think: false` for Qwen3, which otherwise spends the whole output budget on
reasoning and returns an empty message.

The proxy is transparent: request and response bodies are streamed through
unchanged, so tool calls and NDJSON streaming keep working. Only the `think`
key on /api/chat and /api/generate is defaulted. Everything stays on loopback.

Run it with `make api`; point the web app's OLLAMA_BASE_URL at it.
"""

from __future__ import annotations

import base64
import json
import os
import re
import sys
import urllib.error
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from . import db
from .ask import ASK_NUM_PREDICT, ask
from .config import Config, assert_loopback
from .extract import pdf_bytes_to_text
from .matter import (
    MatterCorrupt,
    MatterExists,
    MatterLocked,
    MatterNotFound,
    MatterStore,
)
from .ollama import Ollama

# Ollama routes that take a generation body and accept an explicit `think`.
THINKING_ROUTES = frozenset({"api/chat", "api/generate"})

# Headers that must not be copied between hops.
HOP_BY_HOP = frozenset(
    {
        "connection",
        "keep-alive",
        "transfer-encoding",
        "content-encoding",
        "content-length",
        "host",
    }
)

# How long to wait for Ollama to start answering. Generation itself is unbounded:
# a cold 4B model on CPU can take tens of seconds to load before the first token.
UPSTREAM_TIMEOUT = httpx.Timeout(connect=10.0, read=None, write=60.0, pool=10.0)

# qwen3's Ollama template opens a `thinking` block unconditionally. With
# `think: false` the reasoning is not suppressed, only rerouted into `content`
# as plain text ahead of this marker, so the proxy cuts through it.
THINK_CLOSE = "</think>"

# What the app is told when the model reasoned and never concluded. Returning
# the reasoning as if it were the answer is the failure this guards against.
NO_ANSWER = (
    "No answer: the model did not reach a conclusion before its token budget "
    "ran out. Try again, or ask a narrower question."
)


# Model families whose Ollama template always opens a `thinking` block. Only
# these get the reasoning cut: a model that never thinks emits no marker, and
# cutting its answer would turn every reply into an abstain.
REASONING_MODELS = ("qwen3",)


def is_reasoning_model(model: Any) -> bool:
    return isinstance(model, str) and any(
        family in model.lower() for family in REASONING_MODELS
    )


def should_strip_reasoning(route: str, payload: Any) -> bool:
    """True when this proxy turned thinking off for a model that still thinks.

    `think` absent means the policy below is about to inject `false`; an
    explicit `true` leaves the caller's `thinking` field untouched.
    """
    return (
        route in THINKING_ROUTES
        and isinstance(payload, dict)
        and payload.get("think", False) is False
        and is_reasoning_model(payload.get("model"))
    )


def _text_slot(obj: dict[str, Any]) -> tuple[dict[str, Any], str] | None:
    """The (holder, key) a generation body keeps its text in."""
    message = obj.get("message")
    if isinstance(message, dict) and isinstance(message.get("content"), str):
        return message, "content"
    if isinstance(obj.get("response"), str):
        return obj, "response"
    return None


class ThinkingStripper:
    """Drop a leading reasoning block from one generation.

    Text is held until the `</think>` marker arrives; everything before it is
    reasoning. `closed` says whether an answer ever started, which is what
    distinguishes "cleaned content" from "reasoning only".
    """

    def __init__(self) -> None:
        self._held = ""
        self.closed = False
        self._started = False
        # A turn that only calls a tool never writes `</think>`; its silence is
        # not a failed answer, so the abstain note must not be injected.
        self.saw_tool_calls = False

    def feed(self, text: str) -> str:
        if self.closed:
            if self._started:
                return text
        else:
            self._held += text
            index = self._held.find(THINK_CLOSE)
            if index < 0:
                return ""
            self.closed = True
            text = self._held[index + len(THINK_CLOSE) :]
            self._held = ""
        # The marker is usually followed by a newline or two of its own.
        text = text.lstrip()
        if text:
            self._started = True
        return text


def strip_reasoning(obj: dict[str, Any], stripper: ThinkingStripper) -> None:
    """Rewrite one response object's text in place, adding the abstain note."""
    slot = _text_slot(obj)
    if slot is not None:
        holder, key = slot
        holder[key] = stripper.feed(holder[key])
    message = obj.get("message")
    if isinstance(message, dict) and message.get("tool_calls"):
        stripper.saw_tool_calls = True
    if obj.get("done") and not stripper.closed and not stripper.saw_tool_calls:
        slot = _text_slot(obj)
        holder = slot[0] if slot else obj
        key = slot[1] if slot else "content"
        holder[key] = NO_ANSWER


def _forward_headers(headers: dict[str, str]) -> dict[str, str]:
    return {k: v for k, v in headers.items() if k.lower() not in HOP_BY_HOP}


def dump_request(route: str, payload: Any) -> None:
    """Append the outgoing body to `COUNSEL_PROXY_DUMP` when that is set.

    Development aid for prompt budgeting: it shows exactly what the web app
    asks the model for, including every tool schema. Off unless the variable
    names a file.
    """
    target = os.environ.get("COUNSEL_PROXY_DUMP")
    if not target:
        return
    body_chars = len(json.dumps(payload)) if payload is not None else 0
    with Path(target).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"route": route, "chars": body_chars, "body": payload}) + "\n")


def apply_model_policy(path: str, payload: Any) -> Any:
    """Default thinking off unless the caller asked for it explicitly.

    Non-thinking models ignore `think`, so this needs no model allowlist;
    an explicit `think: true` from the caller always wins.
    """
    if path in THINKING_ROUTES and isinstance(payload, dict) and "think" not in payload:
        return {**payload, "think": False}
    return payload


def actor_name(body: dict[str, Any]) -> str:
    """Who is acting, for the audit row. Local-only, so a label is enough."""
    value = body.get("actor")
    if isinstance(value, str) and value.strip():
        return value.strip()[:64]
    return "local"


_PDF_SUFFIX = re.compile(r"\.pdf$", re.IGNORECASE)


def document_title(filename: str | None) -> str:
    """A filename as a document title: the name, without its extension.

    A matter document carries no section number, so its title *is* the citation
    a quote is attributed to. `Lease, 12 June 2026.pdf` reads as a file on disk;
    the citation should read as the document. Only a trailing `.pdf` goes: the
    rest of the name is the practitioner's, including any other dots in it.
    """
    name = (filename or "").strip()
    return _PDF_SUFFIX.sub("", name).strip()


def body_passphrase(body: dict[str, Any]) -> str | None:
    """An explicit passphrase for this request, else the configured one.

    Sending it per request keeps one shell from holding another matter's key;
    the value is never logged or written to an audit row.
    """
    value = body.get("passphrase")
    return value if isinstance(value, str) and value else None


def _strip_line(line: bytes, stripper: ThinkingStripper) -> list[bytes]:
    """Rewrite one NDJSON chunk, dumping an unparseable one unchanged."""
    if not line.strip():
        return [line]
    try:
        obj = json.loads(line)
    except ValueError:
        return [line + b"\n"]
    if not isinstance(obj, dict):
        return [line + b"\n"]
    strip_reasoning(obj, stripper)
    return [json.dumps(obj).encode() + b"\n"]


def create_app(cfg: Config | None = None) -> FastAPI:
    cfg = cfg or Config.load()
    assert_loopback(cfg.ollama_url, "ollama_url")

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await client.aclose()

    app = FastAPI(
        title="Counsel API", docs_url=None, redoc_url=None, lifespan=lifespan
    )
    upstream = cfg.ollama_url.rstrip("/")
    client = httpx.AsyncClient(timeout=UPSTREAM_TIMEOUT)

    # Built on the first answer, not at import: the ONNX session is ~1 GB and a
    # test client or a health check has no reason to pay for it. A missing model
    # or missing onnxruntime degrades to fusion-only rather than failing asks.
    state: dict[str, Any] = {"reranker": None, "loaded": False}
    matters = MatterStore(cfg.root / "matters", passphrase=cfg.matter_passphrase)

    def reranker() -> Any:
        if not cfg.rerank:
            return None
        if not state["loaded"]:
            state["loaded"] = True
            try:
                from .rerank import build
                state["reranker"] = build(cfg.reranker, threads=cfg.num_thread)
            except Exception as exc:  # noqa: BLE001 - any load failure is non-fatal
                print(f"[rerank] disabled: {exc}", file=sys.stderr)
        return state["reranker"]

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return {"ok": True, "upstream": upstream, "model": cfg.chat_model}

    @app.post("/v1/ask")
    def ask_question(body: dict[str, Any]) -> JSONResponse:
        """Retrieve, locate, splice, verify — or abstain.

        Sync on purpose: blocking SQLite and urllib calls then run in FastAPI's
        threadpool instead of stalling the event loop that streams the proxy.

        `matter_id` scopes the ask to one client matter as well as public law;
        the matter database is decrypted for the duration of the request and
        re-encrypted before the response leaves, with an audit row written in
        between. Without it, the ask reads the corpus only and there is no
        client database to audit into.
        """
        question = str(body.get("question") or "").strip()
        if not question:
            return JSONResponse({"error": "question is required"}, status_code=400)
        matter_id = str(body.get("matter_id") or "").strip() or None
        actor = actor_name(body)
        conn = db.init(cfg.corpus_db)
        try:
            client = Ollama(cfg)

            def answer(matter_conn: Any = None):
                return ask(
                    conn,
                    question,
                    client.embed,
                    lambda prompt: client.chat(
                        [{"role": "user", "content": prompt}],
                        json_mode=True,
                        num_predict=ASK_NUM_PREDICT,
                        think=False,
                    ).content,
                    rerank=reranker(),
                    min_rerank=cfg.min_rerank,
                    rerank_order=cfg.rerank_order,
                    client=client if cfg.judge else None,
                    matter=matter_conn,
                )

            if matter_id:
                try:
                    with matters.open(matter_id, actor=actor,
                                      passphrase=body_passphrase(body)) as session:
                        result = answer(session.conn)
                        db.audit(
                            session.conn,
                            actor,
                            "ask",
                            "matter",
                            matter_id,
                            {
                                "question": question[:500],
                                "status": result.status,
                                "reason": result.reason,
                                "chunk_ids": [c.chunk_id for c in result.citations],
                                "sources": sorted({h.source for h in result.passages}),
                            },
                        )
                except MatterNotFound as exc:
                    return JSONResponse({"error": str(exc)}, status_code=404)
                except MatterLocked as exc:
                    return JSONResponse({"error": str(exc)}, status_code=423)
                except MatterCorrupt as exc:
                    return JSONResponse({"error": str(exc)}, status_code=500)
            else:
                result = answer()
        finally:
            conn.close()
        payload = result.as_dict()
        if matter_id:
            payload["matter_id"] = matter_id
        return JSONResponse(payload)

    @app.post("/v1/matters")
    def create_matter(body: dict[str, Any]) -> JSONResponse:
        title = str(body.get("title") or "").strip()
        if not title:
            return JSONResponse({"error": "title is required"}, status_code=400)
        matter_id = str(body.get("id") or "").strip() or None
        try:
            info = matters.create(matter_id, title, actor=actor_name(body),
                                  passphrase=body_passphrase(body))
        except MatterExists as exc:
            return JSONResponse({"error": str(exc)}, status_code=409)
        except MatterLocked as exc:
            return JSONResponse({"error": str(exc)}, status_code=423)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        return JSONResponse({"matter": info.as_dict()}, status_code=201)

    @app.post("/v1/matters/list")
    def list_matters_with_passphrase(body: dict[str, Any]) -> JSONResponse:
        """List matters with the passphrase this request carries, not the env.

        A POST rather than a query parameter: a passphrase in a URL would end
        up in the server's access log.
        """
        try:
            infos = matters.list(passphrase=body_passphrase(body))
        except MatterLocked as exc:
            return JSONResponse({"error": str(exc)}, status_code=423)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        return JSONResponse({"matters": [info.as_dict() for info in infos]})

    @app.get("/v1/matters/{matter_id}")
    def get_matter(matter_id: str) -> JSONResponse:
        try:
            with matters.open(matter_id, actor="local") as session:
                info = session.info.as_dict()
                info["documents"] = matters.documents(session.conn)
        except MatterNotFound as exc:
            return JSONResponse({"error": str(exc)}, status_code=404)
        except MatterLocked as exc:
            return JSONResponse({"error": str(exc)}, status_code=423)
        except MatterCorrupt as exc:
            return JSONResponse({"error": str(exc)}, status_code=500)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        return JSONResponse({"matter": info})

    @app.post("/v1/matters/{matter_id}/documents")
    def add_document(matter_id: str, body: dict[str, Any]) -> JSONResponse:
        """Ingest UTF-8 text, or a base64 PDF that poppler reads from stdin.

        The PDF and the text extracted from it exist only in memory; nothing
        plaintext is written to disk on the way into the encrypted matter.
        """
        filename = str(body.get("filename") or "").strip() or None
        pdf = body.get("pdf")
        if pdf is not None:
            if not isinstance(pdf, str) or not pdf.strip():
                return JSONResponse(
                    {"error": "pdf must be a base64-encoded PDF"}, status_code=400
                )
            try:
                data = base64.b64decode("".join(pdf.split()), validate=True)
            except ValueError:
                return JSONResponse(
                    {"error": "pdf is not valid base64"}, status_code=400
                )
            try:
                text = pdf_bytes_to_text(data, corpus_cleanup=False)
            except ValueError as exc:
                return JSONResponse({"error": str(exc)}, status_code=400)
            except RuntimeError as exc:
                return JSONResponse({"error": str(exc)}, status_code=500)
        else:
            text = body.get("text")
            if not isinstance(text, str) or not text.strip():
                return JSONResponse(
                    {"error": "text or pdf is required"}, status_code=400
                )
        title = (str(body.get("title") or "").strip()
                 or document_title(filename)
                 or "Untitled document")
        try:
            client = Ollama(cfg)
            result = matters.ingest_text(
                matter_id,
                title=title,
                text=text,
                doc_id=str(body.get("doc_id") or "").strip() or None,
                citation=str(body.get("citation") or "").strip() or None,
                filename=filename,
                embedder=client.embed,
                actor=actor_name(body),
                passphrase=body_passphrase(body),
            )
        except MatterNotFound as exc:
            return JSONResponse({"error": str(exc)}, status_code=404)
        except MatterExists as exc:
            return JSONResponse({"error": str(exc)}, status_code=409)
        except MatterLocked as exc:
            return JSONResponse({"error": str(exc)}, status_code=423)
        except MatterCorrupt as exc:
            return JSONResponse({"error": str(exc)}, status_code=500)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        except urllib.error.URLError as exc:
            return JSONResponse(
                {"error": f"the local embedding model is unreachable: {exc}"},
                status_code=502,
            )
        return JSONResponse({"document": result}, status_code=201)

    @app.get("/v1/matters/{matter_id}/audit")
    def matter_audit(matter_id: str, limit: int = 100) -> JSONResponse:
        try:
            rows = matters.audit(matter_id, limit=limit)
        except MatterNotFound as exc:
            return JSONResponse({"error": str(exc)}, status_code=404)
        except MatterLocked as exc:
            return JSONResponse({"error": str(exc)}, status_code=423)
        except MatterCorrupt as exc:
            return JSONResponse({"error": str(exc)}, status_code=500)
        except ValueError as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)
        return JSONResponse({"audit": rows})

    @app.api_route("/api/{path:path}", methods=["GET", "POST", "DELETE"])
    async def ollama_proxy(path: str, request: Request) -> Any:
        route = f"api/{path}"
        raw = await request.body()
        headers = _forward_headers(dict(request.headers))
        body = raw
        payload: Any = None
        if raw:
            try:
                payload = json.loads(raw)
            except ValueError:
                payload = None
            if payload is not None:
                dump_request(route, payload)
                patched = apply_model_policy(route, payload)
                if patched is not payload:
                    body = json.dumps(patched).encode()
                    headers["content-type"] = "application/json"

        # Only when this proxy is what turned thinking off: a caller that asked
        # for thinking gets the `thinking` field untouched and clean content.
        strip = should_strip_reasoning(route, payload)
        wants_stream = not (isinstance(payload, dict) and payload.get("stream") is False)

        try:
            req = client.build_request(
                request.method, f"{upstream}/{route}", content=body, headers=headers
            )
            resp = await client.send(req, stream=True)
        except httpx.HTTPError as exc:
            return JSONResponse(
                {"error": f"ollama unreachable at {upstream}: {exc}"}, status_code=502
            )

        if strip and not wants_stream:
            data = await resp.aread()
            await resp.aclose()
            try:
                obj = json.loads(data)
            except ValueError:
                return JSONResponse(
                    {"error": "ollama returned a body that is not JSON"},
                    status_code=502,
                )
            if isinstance(obj, dict):
                strip_reasoning(obj, ThinkingStripper())
            return JSONResponse(obj, status_code=resp.status_code)

        async def body_stream() -> AsyncIterator[bytes]:
            try:
                if not strip:
                    async for chunk in resp.aiter_bytes():
                        yield chunk
                    return
                stripper = ThinkingStripper()
                pending = b""
                async for chunk in resp.aiter_bytes():
                    pending += chunk
                    while b"\n" in pending:
                        line, pending = pending.split(b"\n", 1)
                        for out in _strip_line(line, stripper):
                            yield out
                if pending.strip():
                    for out in _strip_line(pending, stripper):
                        yield out
            finally:
                await resp.aclose()

        # aiter_bytes() hands us decoded bytes, so encoding and length are stale.
        return StreamingResponse(
            body_stream(),
            status_code=resp.status_code,
            media_type=resp.headers.get("content-type", "application/x-ndjson"),
        )

    return app


app = create_app()


__all__ = [
    "app",
    "apply_model_policy",
    "create_app",
    "dump_request",
    "is_reasoning_model",
    "NO_ANSWER",
    "REASONING_MODELS",
    "should_strip_reasoning",
    "strip_reasoning",
    "THINKING_ROUTES",
    "THINK_CLOSE",
    "ThinkingStripper",
]
