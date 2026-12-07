/**
 * Why a call to Counsel's local API failed, kept apart so the panels can say
 * which it was.
 *
 * `actions/counsel-api.ts` reports a timeout, an unreachable API and a refused
 * request as different codes. A panel that showed only the message would let a
 * slow ask read like a stopped API, and would invite the user to restart an API
 * that is already running.
 */

export type FailureKind = "timeout" | "unreachable" | "refused";

export const FAILURE_COPY: Record<
  FailureKind,
  { title: string; hint?: string; fallback: string }
> = {
  timeout: {
    title: "Ran out of time",
    hint: "The local model did not finish within the limit. Try a narrower question, or ask again.",
    fallback: "Counsel's local API did not answer in time.",
  },
  unreachable: {
    title: "Local API not running",
    hint: "Start it with `make api` from the counsel directory, then try again.",
    fallback: "Counsel's local API is not answering.",
  },
  refused: {
    title: "Request refused",
    fallback: "Counsel refused the request.",
  },
};

/** The fields the transport and `callAction` put on a thrown error. */
type FailedCall = {
  errorCode?: unknown;
  status?: unknown;
  timedOut?: unknown;
};

/**
 * The kind of failure, or `null` when the error did not come from the
 * transport — a browser that could not read a PDF, a reply missing a field.
 * Those keep their own message and get no heading.
 */
export function failureKind(error: unknown): FailureKind | null {
  const failed = (error ?? {}) as FailedCall;
  // `callAction`'s own ceiling reports no code, only `timedOut` and a 408; from
  // the user's side it is the same wait as the transport's `api_timeout`.
  if (failed.timedOut === true || failed.status === 408) return "timeout";
  if (failed.errorCode === "api_timeout") return "timeout";
  if (failed.errorCode === "api_unreachable") return "unreachable";
  if (failed.errorCode === "api_error") return "refused";
  return null;
}

export function failureMessage(
  error: unknown,
  kind: FailureKind | null,
): string {
  if (error instanceof Error && error.message.trim()) return error.message;
  return kind
    ? FAILURE_COPY[kind].fallback
    : "Counsel could not reach its local API.";
}
