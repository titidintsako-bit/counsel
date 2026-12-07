# First-turn prompt budget

What the web app sends the model on the first turn of a chat, measured rather
than estimated. The budget matters because prompt processing on this CPU is
what pushes the turn past the engine's 120 s first-event abort.

## How these numbers were taken

- `GET /_agent-native/actions/context-manifest-get?threadId=…` returns the
  framework's own per-section token estimate for the last turn.
- `COUNSEL_PROXY_DUMP=/tmp/counsel-dump.jsonl make api` makes the loopback
  proxy append every outgoing request body to that file, which gives exact
  character counts per message and per tool schema.

## Before

| Section | Tokens (est.) |
|---|---|
| Action and MCP tool schemas (18 tools) | 8,378 |
| AGENTS.md (template) | 1,022 |
| Available workspace apps | 671 |
| AGENTS.md (app default) | 557 |
| Available actions prompt | 554 |
| Framework run policy | 354 |
| resource / skills / personal AGENTS.md / runtime context | 1,049 |
| Framework core (custom system prompt) | 115 |
| **System total** | **12,827** |
| Conversation | 190 |
| **Turn total** | **13,017** (~51.3k chars by the 4-chars-per-token estimate) |

## After

`server/plugins/agent-chat.ts` now passes `frameworkTools` with every framework
group off except `contextXray`, `database: "off"`, and a two-entry
`initialToolNames` list. Deferred tools stay reachable through `tool-search`,
which lists them by name instead of loading their schemas.

| Section | Tokens (est.) |
|---|---|
| Action and MCP tool schemas (10 tools) | 4,203 |
| AGENTS.md (template) | 1,022 |
| AGENTS.md (app default) | 557 |
| Available actions prompt | 554 |
| Framework run policy | 354 |
| resource / skills / personal AGENTS.md / runtime context | 1,403 |
| Framework core | 115 |
| **System total** | **7,650** |
| **Turn total** | **8,219** |

Captured request body: **36,504 chars**, of which 15,053 is the system message
and 18,957 is the tool array. That is a 40% cut in system tokens.

Latency was **not** re-measured: the probe turns were aborted after the manifest
was written. Scaling the earlier 165 s measurement by prompt size projects
roughly 100 s to first token — under the 120 s abort, with little headroom.

## What is left (measured, chars per tool)

| Tool | Chars | Note |
|---|---|---|
| `run-code` | 5,789 | dev-mode sandbox only; absent from a production build |
| `connect-builder` | 2,772 | provider setup CTA |
| `tool-search` | 2,162 | the deferral mechanism itself |
| `provider-api-request` | 2,156 | scaffold action; useless offline |
| `ask-question` | 1,914 | first-turn tool |
| `read-attachment` | 1,478 | framework attachment pager |
| `suggest-follow-ups` | 1,365 | framework UI helper |
| `get-framework-context` | 580 | |
| `connect-file-storage` | 496 | setup CTA |
| `view-screen` | 225 | first-turn tool |

Next levers, in order of value: delete `provider-api-request` and stop naming
it in the actions prompt (-2,156); drop the connect CTAs once the app has no
providers to connect (-3,268); turn `contextXray` off after budgeting is
settled. `run-code` cannot be disabled in dev, and needs no action for
production.
