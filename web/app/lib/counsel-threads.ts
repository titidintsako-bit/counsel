/**
 * Counsel's thread store.
 *
 * One ask is one thread: a question, its answer, and the turns that follow it.
 * Transcripts live in localStorage so `/chat` and `/chat/<id>` read the same
 * turns, and the sidebar lists the same threads the transcript renders. The
 * store is module-level so an ask that starts on `/chat` survives the route
 * change to `/chat/<id>` and still delivers its answer.
 */

import type { FailureKind } from "@/lib/counsel-failure";

export type Citation = {
  chunk_id: string;
  citation: string;
  quote: string;
  display: string;
  char_start: number;
  char_end: number;
  verified: string;
};

export type Passage = {
  chunk_id: string;
  source: string;
  citation: string;
  section: string;
  subsection: string | null;
  /** The window shown to the model (`text`) and the whole chunk it came from. */
  text: string;
  full_text: string;
  cosine: number;
};

export type AskResult = {
  status: "answered" | "abstain";
  answer: string;
  reason: string | null;
  citations: Citation[];
  passages: Passage[];
  /** On an abstain: the best candidate the relevance floor rejected. */
  nearest: Passage | null;
  floor: number | null;
  prompt_chars: number;
  elapsed_s: number;
};

export type Turn = {
  id: string;
  question: string;
  matterId?: string | null;
  result: AskResult | null;
  error: string | null;
  /** Why the call failed; `null` when the error was not the transport's. */
  errorKind: FailureKind | null;
  clientSeconds: number | null;
};

export type Thread = {
  id: string;
  title: string;
  updatedAt: number;
  turns: Turn[];
};

const STORAGE_KEY = "counsel.threads.v1";

let threads: Record<string, Thread> = loadThreads();
let version = 0;
const listeners = new Set<() => void>();

function loadThreads(): Record<string, Thread> {
  if (typeof window === "undefined") return {};
  let raw: string | null = null;
  try {
    raw = window.localStorage.getItem(STORAGE_KEY);
  } catch {
    return {};
  }
  if (!raw) return {};
  try {
    const parsed: unknown = JSON.parse(raw);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      return {};
    }
    const restored: Record<string, Thread> = {};
    for (const [id, value] of Object.entries(parsed as Record<string, unknown>)) {
      if (!value || typeof value !== "object") continue;
      const thread = value as Partial<Thread>;
      if (typeof thread.id !== "string" || !Array.isArray(thread.turns)) continue;
      restored[id] = {
        id: thread.id,
        title: typeof thread.title === "string" ? thread.title : "",
        updatedAt: typeof thread.updatedAt === "number" ? thread.updatedAt : 0,
        turns: thread.turns as Turn[],
      };
    }
    return restored;
  } catch {
    return {};
  }
}

function persist() {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(threads));
  } catch {
    // A full or blocked localStorage leaves the in-memory transcript usable.
  }
}

function emit() {
  version += 1;
  persist();
  for (const listener of listeners) listener();
}

if (typeof window !== "undefined") {
  window.addEventListener("storage", (event) => {
    if (event.key !== STORAGE_KEY) return;
    threads = loadThreads();
    version += 1;
    for (const listener of listeners) listener();
  });
}

function newId(): string {
  try {
    return crypto.randomUUID();
  } catch {
    return `t-${Date.now()}-${Math.random().toString(16).slice(2)}`;
  }
}

export function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

/** Bumped on every store change; `useSyncExternalStore` reads it as its snapshot. */
export function getVersion(): number {
  return version;
}

export function getThread(id: string): Thread | undefined {
  return threads[id];
}

/** Newest first, so the sidebar reads like a history. */
export function listThreads(): Thread[] {
  return Object.values(threads).sort((a, b) => b.updatedAt - a.updatedAt);
}

export function createThread(): string {
  const id = newId();
  threads[id] = { id, title: "", updatedAt: Date.now(), turns: [] };
  emit();
  return id;
}

export function startTurn(
  threadId: string,
  question: string,
  matterId: string | null = null,
): Turn {
  const thread =
    threads[threadId] ??
    (threads[threadId] = {
      id: threadId,
      title: "",
      updatedAt: Date.now(),
      turns: [],
    });
  const turn: Turn = {
    id: `turn-${thread.turns.length + 1}`,
    question,
    matterId,
    result: null,
    error: null,
    errorKind: null,
    clientSeconds: null,
  };
  if (!thread.title) thread.title = question;
  thread.turns = [...thread.turns, turn];
  thread.updatedAt = Date.now();
  emit();
  return turn;
}

export function finishTurn(
  threadId: string,
  turnId: string,
  patch: {
    result?: AskResult;
    error?: string;
    errorKind?: FailureKind | null;
    clientSeconds: number;
  },
) {
  const thread = threads[threadId];
  if (!thread) return;
  thread.turns = thread.turns.map((turn) =>
    turn.id === turnId ? { ...turn, ...patch } : turn,
  );
  thread.updatedAt = Date.now();
  emit();
}

export function deleteThread(threadId: string) {
  if (!threads[threadId]) return;
  delete threads[threadId];
  emit();
}

/** A turn with neither a result nor an error is still being answered. */
export function isPending(turn: Turn): boolean {
  return turn.result === null && turn.error === null && turn.clientSeconds === null;
}
