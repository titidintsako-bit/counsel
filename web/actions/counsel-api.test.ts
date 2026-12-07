import {
  type ActionContractError,
  isActionContractError,
} from "@agent-native/core/action";
import { afterEach, describe, expect, it, vi } from "vitest";

import { post } from "./counsel-api";

const API = "http://127.0.0.1:8000";

function stubFetch(
  implementation: (url: string, init: RequestInit) => Promise<Response>,
) {
  vi.stubGlobal("fetch", vi.fn(implementation));
}

/** The refusal `post` throws, so a test can inspect its contract fields. */
async function refusal(request: Promise<unknown>): Promise<ActionContractError> {
  try {
    await request;
  } catch (error) {
    if (!isActionContractError(error)) throw error;
    return error;
  }
  throw new Error("Expected the request to be refused.");
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("post", () => {
  it("keeps a 4xx as the API's refusal, with its reason", async () => {
    stubFetch(
      async () =>
        new Response('{"error":"matter \'m-1\' does not exist"}', {
          status: 404,
        }),
    );

    const error = await refusal(post("/v1/ask", { question: "q" }, 15_000));

    expect(error.errorCode).toBe("api_error");
    expect(error.statusCode).toBe(404);
    expect(error.message).toBe("matter 'm-1' does not exist");
    expect(error.details).toMatchObject({ status: 404 });
  });

  it("maps a 5xx to a 502, keeping the API's reason", async () => {
    stubFetch(
      async () =>
        new Response('{"error":"the corpus is unavailable"}', { status: 503 }),
    );

    const error = await refusal(post("/v1/ask", { question: "q" }, 15_000));

    expect(error.statusCode).toBe(502);
    expect(error.message).toBe("the corpus is unavailable");
    expect(error.details).toMatchObject({ status: 503 });
  });

  it("shows a 4xx body that is not JSON in place of a reason", async () => {
    stubFetch(
      async () =>
        new Response("proxy: upstream refused", { status: 400 }),
    );

    const error = await refusal(post("/v1/matters", { title: "t" }, 15_000));

    expect(error.statusCode).toBe(400);
    expect(error.message).toBe("proxy: upstream refused");
  });

  it("falls back to its own wording when a 4xx body is blank", async () => {
    stubFetch(async () => new Response("   ", { status: 423 }));

    const error = await refusal(post("/v1/matters", { title: "t" }, 15_000));

    expect(error.statusCode).toBe(423);
    expect(error.message).toBe("Counsel's local API refused the request.");
  });

  it("maps a 5xx whose body is not JSON to a 502, showing the body", async () => {
    stubFetch(
      async () => new Response("worker 3 died mid-request", { status: 500 }),
    );

    const error = await refusal(post("/v1/ask", { question: "q" }, 15_000));

    expect(error.statusCode).toBe(502);
    expect(error.message).toBe("worker 3 died mid-request");
  });

  it("fails a 2xx whose body is not JSON with a 502 parse error", async () => {
    stubFetch(async () => new Response("not json at all", { status: 200 }));

    const error = await refusal(post("/v1/ask", { question: "q" }, 15_000));

    expect(error.statusCode).toBe(502);
    expect(error.message).toBe(
      "Counsel's local API returned a body that is not JSON.",
    );
  });

  it("reports a timeout when the request outlives timeoutMs", async () => {
    // Fire the timer by hand: waiting on a real one is a race under load.
    const timer = new AbortController();
    const timeout = vi
      .spyOn(AbortSignal, "timeout")
      .mockReturnValue(timer.signal);

    stubFetch(
      () =>
        new Promise((_resolve, reject) => {
          timer.abort();
          reject(timer.signal.reason);
        }),
    );

    const error = await refusal(post("/v1/ask", { question: "q" }, 180_000));

    expect(timeout).toHaveBeenCalledWith(180_000);
    expect(error.errorCode).toBe("api_timeout");
    expect(error.statusCode).toBe(504);
    expect(error.message).toContain("did not answer within 180s");
    expect(error.details).toMatchObject({ timeoutMs: 180_000 });
  });

  it("reports an unreachable API when the connection is refused", async () => {
    stubFetch(async () => {
      throw new TypeError("fetch failed");
    });

    const error = await refusal(post("/v1/ask", { question: "q" }, 30_000));

    expect(error.errorCode).toBe("api_unreachable");
    expect(error.statusCode).toBe(503);
    expect(error.message).toBe(
      `Counsel's local API is not answering at ${API}.`,
    );
    expect(error.details?.hint).toContain("make api");
  });
});
