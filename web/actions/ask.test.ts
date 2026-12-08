import { afterEach, describe, expect, it, vi } from "vitest";

import ask from "./ask";

/**
 * The `ask` action is the only path from the UI to `/v1/ask`, so it has to be
 * the only place the response shape can be lost. These cases pin the fields the
 * answer card reads: the whole stored chunk behind a quote, and the near miss a
 * refusal reports. A response that predates those fields must degrade to null
 * rather than throw, or an older API silently breaks the page.
 */

const ANSWERED = {
  status: "answered",
  answer: "“to consult with a legal practitioner”\n\n— Test Statute, 1996, s 3(2)",
  reason: null,
  citations: [
    {
      chunk_id: "test-statute:s3(2)",
      citation: "Test Statute, 1996, s 3(2)",
      quote: "to consult with a legal practitioner",
      display: "to consult with a legal practitioner",
      char_start: 10,
      char_end: 45,
      verified: "verbatim",
    },
  ],
  passages: [
    {
      chunk_id: "test-statute:s3(2)",
      source: "corpus",
      citation: "Test Statute, 1996",
      section: "3",
      subsection: "2",
      text: "to consult with a legal practitioner",
      full_text:
        "(2)   Everyone who is detained has the right to consult a legal practitioner.",
      cosine: 0.8123,
    },
  ],
  nearest: null,
  floor: 0.6,
  prompt_chars: 900,
  elapsed_s: 1.5,
};

const ABSTAINED = {
  status: "abstain",
  answer: "No passage in the corpus answers this question. Counsel abstains rather than answer from memory.",
  reason: "no-passages",
  citations: [],
  passages: [],
  nearest: {
    chunk_id: "test-statute:s3(2)",
    source: "corpus",
    citation: "Test Statute, 1996",
    section: "3",
    subsection: "2",
    text: "to consult with a legal practitioner",
    full_text:
      "(2)   Everyone who is detained has the right to consult a legal practitioner.",
    cosine: 0.4123,
  },
  floor: 0.6,
  prompt_chars: 0,
  elapsed_s: 0.13,
};

function stubApi(body: unknown) {
  vi.stubGlobal(
    "fetch",
    vi.fn(
      async () =>
        new Response(JSON.stringify(body), {
          status: 200,
          headers: { "content-type": "application/json" },
        }),
    ),
  );
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("ask action", () => {
  it("keeps the whole stored chunk behind a cited quote", async () => {
    stubApi(ANSWERED);

    const result = await ask.run({ question: "detained practitioner" });

    const [passage] = result.passages;

    expect(result.status).toBe("answered");
    expect(passage?.full_text).toBe(
      "(2)   Everyone who is detained has the right to consult a legal practitioner.",
    );
    // The window the model saw is still its own field; the two are not conflated.
    expect(passage?.text).toBe("to consult with a legal practitioner");
    expect(result.floor).toBe(0.6);
    expect(result.nearest).toBeNull();
  });

  it("keeps the near miss an abstain reports", async () => {
    stubApi(ABSTAINED);

    const result = await ask.run({ question: "chocolate cake recipe" });

    expect(result.status).toBe("abstain");
    expect(result.nearest).not.toBeNull();
    expect(result.nearest?.chunk_id).toBe("test-statute:s3(2)");
    expect(result.nearest?.cosine).toBeCloseTo(0.4123);
    expect(result.nearest?.subsection).toBe("2");
    expect(result.floor).toBe(0.6);
  });

  it("degrades a response without the new fields instead of throwing", async () => {
    // An older API: no `nearest`, no `floor`, and passages carry only the
    // clipped window. The card must still render with what it has.
    const { nearest, floor, ...rest } = ANSWERED;
    const legacy = {
      ...rest,
      passages: ANSWERED.passages.map(({ full_text, ...passage }) => passage),
    };
    stubApi(legacy);

    const result = await ask.run({ question: "detained practitioner" });

    const [passage] = result.passages;
    const [citation] = result.citations;

    expect(result.nearest).toBeNull();
    expect(result.floor).toBeNull();
    expect(passage?.full_text).toBe(passage?.text);
    expect(citation?.verified).toBe("verbatim");
  });
});
