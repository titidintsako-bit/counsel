import { defineAction } from "@agent-native/core/action";
import { z } from "zod";

import { post, record } from "./counsel-api";

/**
 * The UI's answering path.
 *
 * Retrieval, quote splicing and verification live in Counsel's Python API
 * (`POST /v1/ask`), not here. This action is only the transport, so one chat
 * turn costs a single small JSON request to loopback instead of the agent
 * engine's multi-thousand-token first turn. It is not an agent tool: a model is
 * never asked to summarise what it returns.
 */

// A cold qwen3:4b load measured ~56 s on this machine; warm turns are seconds.
// The ceiling only stops a hung Ollama from holding the request forever.
const ASK_TIMEOUT_MS = 180_000;

const citationSchema = z.object({
  chunk_id: z.string(),
  citation: z.string(),
  quote: z.string(),
  display: z.string(),
  char_start: z.number().int().nonnegative(),
  char_end: z.number().int().nonnegative(),
  verified: z.string(),
});

const passageSchema = z.object({
  chunk_id: z.string(),
  source: z.string(),
  citation: z.string(),
  section: z.string(),
  subsection: z.string().nullable(),
  // The window the model was shown, and the whole stored chunk it was cut from.
  text: z.string(),
  full_text: z.string(),
  cosine: z.number(),
});

const answerSchema = z.object({
  status: z.enum(["answered", "abstain"]),
  answer: z.string(),
  reason: z.string().nullable(),
  citations: z.array(citationSchema),
  passages: z.array(passageSchema),
  // On an abstain: the best candidate the relevance floor rejected, and the
  // floor itself, so a refusal can be read rather than guessed at.
  nearest: passageSchema.nullable(),
  floor: z.number().nullable(),
  prompt_chars: z.number().int().nonnegative(),
  elapsed_s: z.number().nonnegative(),
});

function text(value: unknown): string {
  return typeof value === "string" ? value : value == null ? "" : String(value);
}

function number(value: unknown): number {
  return typeof value === "number" && Number.isFinite(value) ? value : 0;
}

/** One passage, whether it was shown to the model or rejected by the floor. */
function passage(value: unknown) {
  const p = record(value);
  return {
    chunk_id: text(p.chunk_id),
    source: text(p.source) || "corpus",
    citation: text(p.citation),
    section: text(p.section),
    subsection: p.subsection == null ? null : text(p.subsection),
    text: text(p.text),
    full_text: text(p.full_text) || text(p.text),
    cosine: number(p.cosine),
  };
}

export default defineAction({
  description:
    "Ask Counsel a legal-research question over the ingested South African statute corpus, optionally scoped to one encrypted client matter. Returns either a quote spliced from the stored text with its citation, source and offsets, or an abstain reason. Never returns generated prose.",
  schema: z.object({
    question: z
      .string()
      .trim()
      .min(1)
      .describe(
        "The legal question, e.g. 'what rights does a detained person have to consult a legal practitioner'.",
      ),
    matter_id: z
      .string()
      .trim()
      .min(1)
      .max(64)
      .optional()
      .describe(
        "An opaque client matter id; searching that matter as well as public law.",
      ),
    passphrase: z
      .string()
      .min(1)
      .optional()
      .describe(
        "The matter passphrase, sent per request and never stored by this action.",
      ),
  }),
  http: { method: "POST" },
  agentTool: false,
  outputSchema: answerSchema,
  run: async ({ question, matter_id, passphrase }) => {
    const parsed = await post(
      "/v1/ask",
      {
        question,
        matter_id: matter_id || undefined,
        passphrase: passphrase || undefined,
      },
      ASK_TIMEOUT_MS,
    );

    const raw = record(parsed);
    const citations = Array.isArray(raw.citations) ? raw.citations : [];
    const passages = Array.isArray(raw.passages) ? raw.passages : [];

    return answerSchema.parse({
      status: raw.status === "answered" ? "answered" : "abstain",
      answer: text(raw.answer),
      reason: raw.reason == null ? null : text(raw.reason),
      citations: citations.map((citation) => {
        const c = record(citation);
        return {
          chunk_id: text(c.chunk_id),
          citation: text(c.citation),
          quote: text(c.quote),
          display: text(c.display) || text(c.quote),
          char_start: number(c.char_start),
          char_end: number(c.char_end),
          verified: text(c.verified),
        };
      }),
      passages: passages.map(passage),
      nearest: raw.nearest == null ? null : passage(raw.nearest),
      floor: typeof raw.floor === "number" ? raw.floor : null,
      prompt_chars: number(raw.prompt_chars),
      elapsed_s: number(raw.elapsed_s),
    });
  },
});
