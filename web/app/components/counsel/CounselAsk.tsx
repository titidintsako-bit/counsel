import { callAction } from "@agent-native/core/client/hooks";
import {
  IconAlertTriangle,
  IconArrowUp,
  IconCircleCheck,
  IconClock,
  IconPlugOff,
  IconQuote,
} from "@tabler/icons-react";
import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from "react";
import { useNavigate } from "react-router";

import { Button } from "@/components/ui/button";
import { chatThreadPath } from "@/lib/chat-paths";
import MatterPanel from "@/components/counsel/MatterPanel";
import {
  FAILURE_COPY,
  failureKind,
  failureMessage,
  type FailureKind,
} from "@/lib/counsel-failure";
import { useMatter } from "@/lib/counsel-matter";
import {
  createThread,
  finishTurn,
  getThread,
  getVersion,
  isPending,
  startTurn,
  subscribe,
  type Turn,
} from "@/lib/counsel-threads";

// The action transport defaults to 60 s, but a cold qwen3:4b turn measured
// 55–75 s. Match the ceiling the `ask` action already uses for its own fetch.
const ASK_TIMEOUT_MS = 180_000;

const EXAMPLES = [
  "What rights does a detained person have to consult a legal practitioner?",
  "Must an arrested person be told why they are being detained?",
];

const FAILURE_ICON = {
  timeout: IconClock,
  unreachable: IconPlugOff,
  refused: IconAlertTriangle,
} satisfies Record<FailureKind, unknown>;

function FailureCard({
  message,
  kind,
}: {
  message: string;
  kind: FailureKind | null;
}) {
  const Icon = kind ? FAILURE_ICON[kind] : IconAlertTriangle;
  const copy = kind ? FAILURE_COPY[kind] : null;
  return (
    <div
      className="flex items-start gap-2 rounded-lg border border-destructive/30 bg-destructive/5 px-4 py-3 text-sm text-destructive"
      role="alert"
    >
      <Icon className="mt-0.5 size-4 shrink-0" aria-hidden="true" />
      <div className="space-y-0.5">
        {copy ? <p className="font-medium">{copy.title}</p> : null}
        <p>{message}</p>
        {copy?.hint ? <p className="text-destructive/80">{copy.hint}</p> : null}
      </div>
    </div>
  );
}

function AnswerCard({ turn }: { turn: Turn }) {
  if (turn.error) {
    return <FailureCard message={turn.error} kind={turn.errorKind} />;
  }

  if (!turn.result) {
    return (
      <p className="animate-pulse text-sm text-muted-foreground" role="status">
        Searching the corpus, then locating the quote…
      </p>
    );
  }

  const { result, clientSeconds } = turn;

  if (result.status === "abstain") {
    return (
      <div className="rounded-lg border border-border bg-muted/40 px-4 py-3">
        <p className="flex items-center gap-2 text-sm font-medium">
          <IconAlertTriangle className="size-4 text-muted-foreground" aria-hidden="true" />
          No verified answer
        </p>
        <p className="mt-1 text-sm text-muted-foreground">{result.answer}</p>
        {result.nearest ? (
          <p className="mt-2 text-xs text-muted-foreground">
            Closest passage:{" "}
            <span className="text-foreground/80">{result.nearest.citation}</span>
            {result.nearest.section
              ? `, s ${result.nearest.section}${result.nearest.subsection ? `(${result.nearest.subsection})` : ""}`
              : null}{" "}
            at cosine {result.nearest.cosine.toFixed(3)}
            {result.floor != null
              ? `, below the ${result.floor.toFixed(2)} floor`
              : null}
            {" — "}a near miss, not an answer.
          </p>
        ) : null}
        <dl className="mt-3 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground">
          <div className="flex gap-1">
            <dt>reason</dt>
            <dd className="font-mono">{result.reason ?? "unknown"}</dd>
          </div>
          {turn.matterId ? (
            <div className="flex gap-1">
              <dt>matter</dt>
              <dd className="font-mono">{turn.matterId}</dd>
            </div>
          ) : null}
          <div className="flex gap-1">
            <dt>passages</dt>
            <dd className="font-mono">{result.passages.length}</dd>
          </div>
          <div className="flex gap-1">
            <dt>latency</dt>
            <dd className="font-mono">
              {clientSeconds?.toFixed(2)}s
              {result.elapsed_s ? ` (ask ${result.elapsed_s}s)` : ""}
            </dd>
          </div>
        </dl>
      </div>
    );
  }

  const [citation] = result.citations;
  // The whole subsection the quote was cut from. `passages` is what the model
  // was shown; the full chunk is what a reader needs to check the quote in
  // context, and it costs nothing to carry alongside.
  const passage =
    result.passages.find((candidate) => candidate.chunk_id === citation?.chunk_id) ??
    result.passages[0];
  return (
    <figure className="rounded-lg border border-border bg-card px-4 py-3">
      <IconQuote className="size-4 text-muted-foreground" aria-hidden="true" />
      <blockquote className="mt-1 font-serif text-[15px] leading-relaxed">
        {citation ? citation.display : result.answer}
      </blockquote>
      {citation ? (
        <>
          <figcaption className="mt-2 text-sm font-medium">
            — {citation.citation}
          </figcaption>
          <dl className="mt-3 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground">
            <div className="flex items-center gap-1">
              <IconCircleCheck className="size-3.5" aria-hidden="true" />
              <dt className="sr-only">verification</dt>
              <dd className="font-mono">{citation.verified}</dd>
            </div>
            <div className="flex gap-1">
              <dt>chars</dt>
              <dd className="font-mono">
                {citation.char_start}–{citation.char_end}
              </dd>
            </div>
            <div className="flex gap-1">
              <dt>chunk</dt>
              <dd className="font-mono">{citation.chunk_id}</dd>
            </div>
            {turn.matterId ? (
              <div className="flex gap-1">
                <dt>matter</dt>
                <dd className="font-mono">{turn.matterId}</dd>
              </div>
            ) : null}
            <div className="flex gap-1">
              <dt>considered</dt>
              <dd className="font-mono">{result.passages.length}</dd>
            </div>
            <div className="flex gap-1">
              <dt>prompt</dt>
              <dd className="font-mono">{result.prompt_chars} chars</dd>
            </div>
            <div className="flex gap-1">
              <dt>latency</dt>
              <dd className="font-mono">
                {clientSeconds?.toFixed(2)}s
                {result.elapsed_s ? ` (ask ${result.elapsed_s}s)` : ""}
              </dd>
            </div>
          </dl>
          {passage ? (
            <details className="mt-3 border-t border-border pt-2">
              <summary className="cursor-pointer text-xs text-muted-foreground">
                Read the whole passage — {passage.full_text.trim().length.toLocaleString()}{" "}
                characters
              </summary>
              <pre className="mt-2 max-h-64 overflow-y-auto whitespace-pre-wrap font-serif text-[13px] leading-relaxed text-foreground/90">
                {passage.full_text.trim()}
              </pre>
              <p className="mt-1 text-xs text-muted-foreground">
                The quote above is the verified slice; this is the rest of the same chunk.
              </p>
            </details>
          ) : null}
        </>
      ) : null}
    </figure>
  );
}

/**
 * The one ask surface. `/chat` and `/chat/<id>` both render it: a new question
 * creates the thread and navigates to its URL, so there is never a transcript
 * on `/chat` and a second one behind a thread id.
 */
export default function CounselAsk({ threadId }: { threadId?: string }) {
  const navigate = useNavigate();
  const [question, setQuestion] = useState("");
  const matter = useMatter();
  const matterId = matter.selected;
  const passphrase = matter.passphrase;
  useSyncExternalStore(subscribe, getVersion, getVersion);

  const turns = threadId ? (getThread(threadId)?.turns ?? []) : [];
  const pending = turns.some(isPending);
  const endRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ block: "end", behavior: "smooth" });
  }, [turns.length]);

  const ask = useCallback(
    async (text: string) => {
      const trimmed = text.trim();
      if (!trimmed || pending) return;
      const id = threadId ?? createThread();
      const turn = startTurn(id, trimmed, matterId || null);
      // The store holds the pending turn, so the thread page mounts with the
      // question already in it and the in-flight answer still lands there.
      if (!threadId) navigate(chatThreadPath(id), { replace: true });
      const started = performance.now();
      try {
        const result = await callAction(
          "ask",
          {
            question: trimmed,
            matter_id: matterId || undefined,
            passphrase: passphrase || undefined,
          },
          { timeoutMs: ASK_TIMEOUT_MS },
        );
        finishTurn(id, turn.id, {
          result,
          clientSeconds: (performance.now() - started) / 1000,
        });
      } catch (error) {
        const kind = failureKind(error);
        finishTurn(id, turn.id, {
          error: failureMessage(error, kind),
          errorKind: kind,
          clientSeconds: (performance.now() - started) / 1000,
        });
      }
    },
    [matterId, navigate, passphrase, pending, threadId],
  );

  function submit() {
    const text = question;
    setQuestion("");
    void ask(text);
  }

  return (
    <div className="flex h-full min-h-0 flex-col overflow-y-auto bg-background">
      <div className="mx-auto flex w-full max-w-3xl flex-col gap-6 px-4 py-8">
        <header className="space-y-1">
          <h1 className="text-2xl font-semibold tracking-tight">Counsel</h1>
          <p className="text-sm text-muted-foreground">
            Answers quote the statute or abstain. Everything runs on this machine.
          </p>
        </header>

        <MatterPanel />

        {turns.length === 0 ? (
          <div className="space-y-2">
            <p className="text-sm text-muted-foreground">Try one of these:</p>
            <ul className="space-y-1">
              {EXAMPLES.map((example) => (
                <li key={example}>
                  <button
                    type="button"
                    className="text-start text-sm text-foreground/80 underline-offset-4 hover:underline"
                    onClick={() => void ask(example)}
                  >
                    {example}
                  </button>
                </li>
              ))}
            </ul>
          </div>
        ) : null}

        <div className="flex flex-col gap-6">
          {turns.map((turn) => (
            <div key={turn.id} className="flex flex-col gap-3">
              <p className="text-sm font-medium">{turn.question}</p>
              <AnswerCard turn={turn} />
            </div>
          ))}
          <div ref={endRef} />
        </div>

        <form
          className="sticky bottom-0 flex items-end gap-2 rounded-xl border border-border bg-background p-2 shadow-sm"
          onSubmit={(event) => {
            event.preventDefault();
            submit();
          }}
        >
          <textarea
            className="max-h-40 min-h-[2.5rem] flex-1 resize-none bg-transparent px-2 py-2 text-sm outline-none placeholder:text-muted-foreground"
            rows={1}
            value={question}
            placeholder="Ask about the South African Constitution…"
            aria-label="Legal question"
            onChange={(event) => setQuestion(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter" && !event.shiftKey) {
                event.preventDefault();
                submit();
              }
            }}
          />
          <Button
            type="submit"
            size="icon"
            aria-label="Ask"
            disabled={pending || question.trim().length === 0}
          >
            <IconArrowUp className="size-4" aria-hidden="true" />
          </Button>
        </form>
      </div>
    </div>
  );
}
