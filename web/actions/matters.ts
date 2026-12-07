import { defineAction, fail } from "@agent-native/core/action";
import { z } from "zod";

import { post } from "./counsel-api";

/**
 * The UI's path to the encrypted client matters.
 *
 * The passphrase travels per request, the same way `ask` scopes a question:
 * the action does not keep it, and it is never put in a URL where it would
 * land in an access log. A PDF is base64 in the JSON body, not multipart: the
 * action transport is JSON and the API decodes and extracts it in memory.
 */
const MATTER_TIMEOUT_MS = 15_000;
// Chunk embeddings for a large document can outlast the ordinary matter
// timeout, so ingest gets the same ceiling as an ask.
const INGEST_TIMEOUT_MS = 180_000;

const matterSchema = z.object({
  id: z.string(),
  title: z.string(),
  documents: z.number().int().nonnegative(),
  chunks: z.number().int().nonnegative(),
  locked: z.boolean(),
});

const documentSchema = z.object({
  id: z.string(),
  title: z.string(),
  chunks: z.number().int().nonnegative(),
  sha256: z.string(),
  citation: z.string(),
});

const resultSchema = z.object({
  matters: z.array(matterSchema).optional(),
  matter: matterSchema.optional(),
  document: documentSchema.optional(),
});

export default defineAction({
  description:
    "List or create Counsel's encrypted client matters, or add a PDF document to one. A matter is returned with its opaque id, title, document and chunk counts, and whether the passphrase can read it.",
  schema: z.object({
    operation: z
      .enum(["list", "create", "ingest"])
      .describe("List matters, create one from `title`, or ingest `pdf` into `matter_id`."),
    passphrase: z
      .string()
      .min(1)
      .describe(
        "The matter passphrase, held in memory by the chat tab and sent per request.",
      ),
    matter_id: z
      .string()
      .trim()
      .min(1)
      .max(64)
      .regex(/^[a-z0-9-]+$/)
      .optional()
      .describe("The matter that receives the PDF; required when ingesting."),
    title: z
      .string()
      .trim()
      .min(1)
      .max(200)
      .optional()
      .describe("The matter title, required when creating."),
    filename: z
      .string()
      .trim()
      .min(1)
      .max(255)
      .optional()
      .describe("The PDF's original filename, used as its title when no title is given."),
    pdf: z
      .string()
      .min(1)
      .optional()
      .describe("Base64 PDF bytes; required when ingesting."),
  }),
  http: { method: "POST" },
  agentTool: false,
  outputSchema: resultSchema,
  run: async ({ operation, passphrase, matter_id, title, filename, pdf }) => {
    if (operation === "create" && !title) {
      fail("A matter title is required.", {
        errorCode: "title_required",
        statusCode: 400,
      });
    }
    if (operation === "ingest" && !matter_id) {
      fail("Choose a matter before adding a PDF.", {
        errorCode: "matter_required",
        statusCode: 400,
      });
    }
    if (operation === "ingest" && !pdf) {
      fail("Choose a PDF to add.", {
        errorCode: "pdf_required",
        statusCode: 400,
      });
    }

    const parsed =
      operation === "list"
        ? await post("/v1/matters/list", { passphrase }, MATTER_TIMEOUT_MS)
        : operation === "create"
          ? await post("/v1/matters", { passphrase, title }, MATTER_TIMEOUT_MS)
          : await post(
              `/v1/matters/${encodeURIComponent(matter_id!)}/documents`,
              { passphrase, filename, pdf },
              INGEST_TIMEOUT_MS,
            );
    return resultSchema.parse(parsed);
  },
});
