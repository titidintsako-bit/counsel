/**
 * The selected client matter, and the passphrase that unlocks it.
 *
 * The passphrase is held in memory for the life of the tab only. Writing it
 * to localStorage or sessionStorage would put the key beside the sealed matter
 * database, which is the one thing the envelope format exists to prevent; a
 * reload therefore asks for it again on purpose.
 */

import { callAction } from "@agent-native/core/client/hooks";
import { useSyncExternalStore } from "react";

import {
  failureKind,
  failureMessage,
  type FailureKind,
} from "@/lib/counsel-failure";

export type Matter = {
  id: string;
  title: string;
  documents: number;
  chunks: number;
  locked: boolean;
};

export type MatterDocument = {
  id: string;
  title: string;
  chunks: number;
  sha256: string;
  citation: string;
};

export type MatterState = {
  passphrase: string;
  selected: string;
  matters: Matter[];
  error: string | null;
  /** Why the call failed; `null` when the error was not the transport's. */
  errorKind: FailureKind | null;
  notice: string | null;
  busy: boolean;
  uploading: boolean;
};

// Mirrors `MAX_PDF_BYTES` in the API. Checking here avoids sending a file the
// server would reject after the browser has already base64-encoded it.
const MAX_PDF_BYTES = 25 * 1024 * 1024;

const initial: MatterState = {
  passphrase: "",
  selected: "",
  matters: [],
  error: null,
  errorKind: null,
  notice: null,
  busy: false,
  uploading: false,
};

let state: MatterState = initial;
let version = 0;
const listeners = new Set<() => void>();

function set(patch: Partial<MatterState>) {
  state = { ...state, ...patch };
  version += 1;
  for (const listener of listeners) listener();
}

export function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

export function getMatterState(): MatterState {
  return state;
}

export function useMatter(): MatterState {
  return useSyncExternalStore(subscribe, getMatterState, getMatterState);
}

// A refusal or a failed call is the transport's; a blank title or an unread PDF
// is the form's, and keeps its own message with no failure kind.
function failure(error: unknown): Pick<MatterState, "error" | "errorKind"> {
  const kind = failureKind(error);
  return { error: failureMessage(error, kind), errorKind: kind };
}

function readPdf(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new Error("The browser could not read that PDF."));
    reader.onload = () => {
      const result = reader.result;
      if (typeof result !== "string") {
        reject(new Error("The browser could not read that PDF."));
        return;
      }
      const comma = result.indexOf(",");
      if (comma < 0) {
        reject(new Error("The browser could not read that PDF."));
        return;
      }
      resolve(result.slice(comma + 1));
    };
    reader.readAsDataURL(file);
  });
}

export function setPassphrase(passphrase: string) {
  set({ passphrase, error: null, errorKind: null, notice: null });
}

export function selectMatter(id: string) {
  const matter = state.matters.find((candidate) => candidate.id === id);
  if (matter?.locked) {
    set({ error: "That matter needs a different passphrase.", errorKind: null });
    return;
  }
  set({ selected: id, error: null, errorKind: null, notice: null });
}

export async function listMatters() {
  if (state.busy || state.uploading) return;
  if (!state.passphrase.trim()) {
    set({ error: "Enter the matter passphrase, then unlock.", errorKind: null });
    return;
  }
  set({ busy: true, error: null, errorKind: null, notice: null });
  try {
    const result = (await callAction(
      "matters",
      { operation: "list", passphrase: state.passphrase },
      { timeoutMs: 30_000 },
    )) as { matters?: Matter[] } | undefined;
    const matters = Array.isArray(result?.matters) ? result.matters : [];
    const selected = matters.some((matter) => matter.id === state.selected && !matter.locked)
      ? state.selected
      : "";
    set({ matters, selected, busy: false });
  } catch (error) {
    set({ busy: false, ...failure(error) });
  }
}

export async function createMatter(title: string): Promise<boolean> {
  if (state.busy || state.uploading) return false;
  const trimmed = title.trim();
  if (!trimmed) {
    set({ error: "Enter a matter title.", errorKind: null });
    return false;
  }
  if (!state.passphrase.trim()) {
    set({ error: "Enter the matter passphrase first.", errorKind: null });
    return false;
  }
  set({ busy: true, error: null, errorKind: null, notice: null });
  try {
    const result = (await callAction(
      "matters",
      { operation: "create", passphrase: state.passphrase, title: trimmed },
      { timeoutMs: 30_000 },
    )) as { matter?: Matter } | undefined;
    const matter = result?.matter;
    if (!matter) throw new Error("Counsel did not return the new matter.");
    const matters = [...state.matters.filter((item) => item.id !== matter.id), matter];
    set({ matters, selected: matter.id, busy: false });
    return true;
  } catch (error) {
    set({ busy: false, ...failure(error) });
    return false;
  }
}

export async function uploadPdf(file: File): Promise<boolean> {
  if (state.busy || state.uploading) return false;
  const matterId = state.selected;
  if (!matterId) {
    set({ error: "Choose or create a matter before adding a PDF.", errorKind: null });
    return false;
  }
  if (!state.passphrase.trim()) {
    set({ error: "Enter the matter passphrase first.", errorKind: null });
    return false;
  }
  if (!/\.pdf$/i.test(file.name) && file.type !== "application/pdf") {
    set({ error: "Choose a PDF file.", errorKind: null });
    return false;
  }
  if (file.size === 0) {
    set({ error: "That PDF is empty.", errorKind: null });
    return false;
  }
  if (file.size > MAX_PDF_BYTES) {
    set({ error: "That PDF is larger than 25 MiB.", errorKind: null });
    return false;
  }

  // Capture the key with the matter: an edit while the browser reads the file
  // must not change which passphrase this upload was authorized with.
  const passphrase = state.passphrase;
  set({ uploading: true, error: null, errorKind: null, notice: null });
  try {
    const pdf = await readPdf(file);
    const result = (await callAction(
      "matters",
      {
        operation: "ingest",
        passphrase,
        matter_id: matterId,
        filename: file.name,
        pdf,
      },
      { timeoutMs: 180_000 },
    )) as { document?: MatterDocument } | undefined;
    const document = result?.document;
    if (!document) throw new Error("Counsel did not return the ingested document.");
    const matters = state.matters.map((matter) =>
      matter.id === matterId
        ? {
            ...matter,
            documents: matter.documents + 1,
            chunks: matter.chunks + document.chunks,
          }
        : matter,
    );
    set({
      matters,
      uploading: false,
      notice: `Added “${document.title}” (${document.chunks} ${
        document.chunks === 1 ? "chunk" : "chunks"
      }).`,
    });
    return true;
  } catch (error) {
    set({ uploading: false, ...failure(error) });
    return false;
  }
}
