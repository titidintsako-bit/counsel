# agent-native: offline verification

Measured on 26 November 2026 on the target laptop (Intel i7-8550U, no GPU,
15 GiB RAM) before committing the UI layer. Every claim below has a command
behind it.

## Verdict

| Question | Answer | Evidence |
|---|---|---|
| Runs fully offline? | **Yes.** Boots, serves, and initialises its database inside a network namespace with no route off the machine. | `scripts/verify-offline-web.sh` → `HTTP 200`, 155,279 bytes, PGlite 47 MB |
| Telemetry off? | **Yes, once disabled.** It is **on by default**; one command turns it off persistently. | `telemetry disable` → `~/.agent-native/telemetry.json` = `{"enabled": false}` |
| Local model provider? | **Yes, first class.** Ollama is a `kind: "local"` provider with `OLLAMA_BASE_URL` defaulting to `http://127.0.0.1:11434`. | `/_agent-native/agent-engine/ollama-models` returned the local model list; engine test returned `"OK"` |
| PGlite? | **Yes.** `DATABASE_URL=pglite:./data/pglite` is the documented local default and it is already a dependency. | `web/data/pglite` created on boot; offline run created 47 MB |

**Overall: agent-native can carry Counsel.** It is not offline by accident —
it has an explicit local provider and a documented local database — but three
things must be pinned, and one upstream packaging bug must be worked around.

## Evidence

### 1. It boots and serves with no network

```
$ ./scripts/offline-check.sh bash scripts/verify-offline-web.sh
offline-check: network isolated (loopback only)
offline HTTP status: 200
offline bytes: 155279
<title>Welcome</title>
pglite: initialised with no network (47M)
offline boot: OK
```

The wrapper only proceeds after a real TCP connect to `1.1.1.1:443` fails
inside the namespace. DNS is deliberately *not* used as the check: nscd answers
`getent hosts example.com` from a cache over a unix socket even with no network,
which produced a false failure on the first attempt.

### 2. No outbound sockets while running

```
$ ss -tnp | grep node | grep -v '127.0.0.1\|\[::1\]'
(no output)
```

The only established connection held by the whole dev stack:

```
ESTAB 0 0 127.0.0.1:60130 127.0.0.1:11434 users:(("node-MainThread",...))
```

That is the app talking to Ollama. Nothing else.

### 3. Telemetry is on by default

```
$ agent-native telemetry status
Agent-Native telemetry is on.
```

After disabling:

```
$ agent-native telemetry disable
Agent-Native telemetry is off on this machine.
$ cat ~/.agent-native/telemetry.json
{ "notifiedAt": "...", "enabled": false }
```

`DO_NOT_TRACK=1` and `AGENT_NATIVE_TELEMETRY_DISABLED=1` are also set in
`web/.env`, so any CI or fresh shell stays off. The CLI endpoint is
`https://analytics.agent-native.com/track`; it is referenced only by
`dist/cli/telemetry.js`, `dist/client/analytics.js` and `dist/server/analytics.js`
(app analytics are opt-in and unconfigured here).

### 4. Local provider wiring

Source of truth, `@agent-native/core/dist/client/agent-provider-catalog.js`:

```js
ollama: { ... engine: "ai-sdk:ollama", endpointKey: "OLLAMA_BASE_URL",
          kind: "local", supportsEndpoint: true, supportsCustomModel: true }
```

`OLLAMA_DEFAULT_BASE_URL = "http://127.0.0.1:11434"`, and the registry validates
Ollama endpoints with `allowPrivate: true, isOllama: true`, so loopback and LAN
addresses are accepted while cloud endpoints still go through normal checks.

Pinned with the framework's own action:

```
POST /_agent-native/actions/manage-agent-engine
{"action":"set","engine":"ai-sdk:ollama","model":"phi3:mini"}
→ {"ok":true, "effective":{"configured":true,"engine":"ai-sdk:ollama",...}}
```

Connectivity test (a real generation through the agent engine):

```
{"action":"test","engine":"ai-sdk:ollama","model":"phi3:mini"}
→ {"ok":true,"latencyMs":29605,"response":"OK","stopReason":"end_turn"}
```

The same test with the model we actually use, routed through `make api`:

```
{"action":"test","engine":"ai-sdk:ollama","model":"qwen3:4b"}
→ {"ok":true,"engine":"ai-sdk:ollama","model":"qwen3:4b","latencyMs":30135,
   "response":"Hmm, the user just asked me to reply with exactly \"OK\"...",
   "stopReason":"end_turn",
   "capabilities":{"thinking":false,...}}
```

Before the proxy, the identical call returned `"response":""`. `thinking:false`
in the reported capabilities is the proxy's `think:false` taking effect.

## Problems found, and what we did

| Problem | Impact | Resolution |
|---|---|---|
| Template pinned `@agent-native/toolkit@0.234.0`, which is **not published** (`core`/`agentkit` are 0.234.0, `toolkit` stops at 0.231.0) | `pnpm install` fails outright on a fresh scaffold | Pinned all three to `0.231.0`, the newest coherent release |
| Vite `optimizeDeps.include` expects `style-to-js` hoisted; pnpm's strict linking hides it | Dev server dies: `Failed to resolve dependency: ... style-to-js` | Added `style-to-js` as a devDependency |
| `qwen3:4b` returns an **empty** response through the engine (`latencyMs: 78674, response: ""`) | Chat appears broken with the model we started with | Root cause: Qwen3 thinking mode, and the engine cannot send `think`. Fixed with a loopback Ollama proxy (`api/counsel/server.py`, `make api`) that defaults `think:false`, plus `OLLAMA_BASE_URL=http://127.0.0.1:8000` in `web/.env`. `qwen3:4b` was already the instruct build; no other model was needed |

## Caveats (not verified)

- A **full chat turn in the browser** does not finish on this CPU, and the
  limit is prompt-processing speed, not routing. The first request carries
  ~17k chars of system prompt plus ~18 tools / ~34k chars of schema; a
  representative ~39k-char prompt measured **165 s to first token** and 246 s
  total through the proxy, while the engine aborts a silent model call after a
  fixed `FIRST_STREAM_EVENT_TIMEOUT_MS = 120_000`
  (`@agent-native/core/dist/agent/engine/first-event-timeout.js`), so the UI
  reports "Model did not respond — retrying". There is no env/config override
  for that constant. Engine-path replies are verified end to end; making the
  streaming UI turn usable needs either a smaller per-turn prompt/tool set or
  faster hardware (M1 job).
- **Production build** (`agent-native build`) and the `AUTH_DISABLED` path on a
  shared deployment were not tested. Local dev only.
- The offline test proves the **app** needs no internet. Ollama still listens on
  loopback on the same host; a true single-namespace test of app + model is a
  packaging-task (M6) item.
- `@agent-native/otel` is installed but no exporter is configured
  (`OTEL_EXPORTER_OTLP_*` unset), so traces stay local.

## Reproduce

```bash
cd counsel/web && pnpm install && pnpm dev          # normal
cd counsel && ./scripts/offline-check.sh \
  bash scripts/verify-offline-web.sh                # air-gapped
curl -s localhost:3100/_agent-native/agent-engine/ollama-models
```
