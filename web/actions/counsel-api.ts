import { fail } from "@agent-native/core/action";

/**
 * The one transport from the UI to Counsel's local API, shared by the `ask` and
 * `matters` actions so their status, error and JSON handling cannot drift.
 *
 * Not configurable on purpose: the endpoint is loopback-only, and
 * `api/counsel/config.py` refuses a non-loopback endpoint anyway.
 */
const API_URL = "http://127.0.0.1:8000";

export function record(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" ? (value as Record<string, unknown>) : {};
}

/** The API's own `error` message, or a short body slice when it is not JSON. */
function serverError(body: string): string {
  try {
    const message = record(JSON.parse(body)).error;
    if (typeof message === "string" && message.trim()) return message;
  } catch {
    // Not JSON: the body is only a detail for the developer.
  }
  return body.trim().slice(0, 300) || "Counsel's local API refused the request.";
}

/** POST JSON to the API and return its parsed body, or fail with its reason. */
export async function post(
  path: string,
  body: unknown,
  timeoutMs: number,
): Promise<unknown> {
  const signal = AbortSignal.timeout(timeoutMs);
  let response: Response;
  try {
    response = await fetch(`${API_URL}${path}`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(body),
      signal,
    });
  } catch {
    // The timer only fires here when the request ran out of time; a refused
    // connection leaves it unfired. A request that was answered but slow must
    // not be told to start an API that is already running.
    if (signal.aborted) {
      fail(
        `Counsel's local API did not answer within ${timeoutMs / 1000}s.`,
        {
          errorCode: "api_timeout",
          statusCode: 504,
          details: { timeoutMs },
        },
      );
    }
    fail(`Counsel's local API is not answering at ${API_URL}.`, {
      errorCode: "api_unreachable",
      statusCode: 503,
      details: { hint: "Start it with `make api` from the counsel directory." },
    });
  }

  const text = await response.text();
  if (!response.ok) {
    // A 4xx is the API refusing this request — a PDF that is too large,
    // unreadable, or not base64; a matter that does not exist or is locked —
    // so it keeps that status and reads as a client error. Only a failure on
    // the API's own side is a bad gateway.
    const refused = response.status >= 400 && response.status < 500;
    fail(serverError(text), {
      errorCode: "api_error",
      statusCode: refused ? response.status : 502,
      details: { status: response.status, body: text.slice(0, 500) },
    });
  }

  try {
    return JSON.parse(text);
  } catch {
    return fail("Counsel's local API returned a body that is not JSON.", {
      errorCode: "api_error",
      statusCode: 502,
    });
  }
}
