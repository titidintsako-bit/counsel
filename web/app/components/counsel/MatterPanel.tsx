import {
  IconAlertTriangle,
  IconClock,
  IconLock,
  IconPlugOff,
  IconPlus,
  IconUpload,
} from "@tabler/icons-react";
import { useRef, useState } from "react";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { FAILURE_COPY, type FailureKind } from "@/lib/counsel-failure";
import {
  createMatter,
  listMatters,
  selectMatter,
  setPassphrase,
  uploadPdf,
  useMatter,
} from "@/lib/counsel-matter";

const FAILURE_ICON = {
  timeout: IconClock,
  unreachable: IconPlugOff,
  refused: IconAlertTriangle,
} satisfies Record<FailureKind, unknown>;

/**
 * Choose or create the client matter an ask searches, collect its phrase, and
 * add PDFs. The passphrase never leaves this tab's memory; see
 * `counsel-matter.ts`.
 */
export default function MatterPanel() {
  const state = useMatter();
  const [title, setTitle] = useState("");
  const [pdf, setPdf] = useState<File | null>(null);
  const pdfInput = useRef<HTMLInputElement | null>(null);
  const selected =
    state.matters.find((matter) => matter.id === state.selected) ?? null;
  const FailureIcon = state.errorKind ? FAILURE_ICON[state.errorKind] : null;
  const copy = state.errorKind ? FAILURE_COPY[state.errorKind] : null;

  return (
    <section className="rounded-xl border border-border bg-muted/20 p-3">
      <div className="flex flex-wrap items-center gap-2">
        <IconLock className="size-4 text-muted-foreground" aria-hidden="true" />
        <h2 className="text-sm font-medium">Client matter</h2>
        <span className="rounded-full border border-border bg-background px-2 py-0.5 text-xs text-muted-foreground">
          {selected ? selected.title || selected.id : "public corpus only"}
        </span>
      </div>

      <div className="mt-2 grid gap-2 sm:grid-cols-[1fr_auto]">
        <Input
          type="password"
          autoComplete="off"
          spellCheck={false}
          value={state.passphrase}
          placeholder="Matter passphrase (held in memory for this tab)"
          aria-label="Matter passphrase"
          onChange={(event) => setPassphrase(event.target.value)}
        />
        <Button
          type="button"
          variant="outline"
          size="sm"
          className="h-9"
          disabled={state.busy || state.uploading}
          onClick={() => void listMatters()}
        >
          {state.busy ? "Unlocking…" : "Unlock"}
        </Button>
      </div>

      <div className="mt-2">
        <select
          className="h-9 w-full rounded-md border border-input bg-background px-2 text-sm outline-none"
          aria-label="Client matter"
          value={state.selected}
          disabled={state.busy || state.uploading}
          onChange={(event) => selectMatter(event.target.value)}
        >
          <option value="">Public corpus only</option>
          {state.matters.map((matter) => (
            <option key={matter.id} value={matter.id} disabled={matter.locked}>
              {matter.title || matter.id}
              {matter.locked ? " (locked)" : ""}
            </option>
          ))}
        </select>
      </div>

      <details className="mt-2">
        <summary className="cursor-pointer text-xs text-muted-foreground">
          Create a matter
        </summary>
        <form
          className="mt-2 grid gap-2 sm:grid-cols-[1fr_auto]"
          onSubmit={(event) => {
            event.preventDefault();
            void createMatter(title).then((created) => {
              if (created) setTitle("");
            });
          }}
        >
          <Input
            value={title}
            placeholder="New matter title"
            aria-label="New matter title"
            onChange={(event) => setTitle(event.target.value)}
          />
          <Button
            type="submit"
            variant="secondary"
            size="sm"
            className="h-9"
            disabled={state.busy || state.uploading || title.trim().length === 0}
          >
            <IconPlus className="size-4" aria-hidden="true" />
            Create
          </Button>
        </form>
      </details>

      {selected ? (
        <>
          <div className="mt-2 grid gap-2 sm:grid-cols-[1fr_auto]">
            <input
              ref={pdfInput}
              type="file"
              accept="application/pdf,.pdf"
              aria-label="PDF to add to this matter"
              className="block h-9 w-full cursor-pointer rounded-md border border-input bg-background p-1 text-xs text-muted-foreground file:mr-2 file:h-7 file:rounded file:border-0 file:bg-muted file:px-2 file:text-xs file:font-medium hover:file:bg-muted/80"
              disabled={state.uploading}
              onChange={(event) => setPdf(event.target.files?.[0] ?? null)}
            />
            <Button
              type="button"
              variant="secondary"
              size="sm"
              className="h-9"
              disabled={state.busy || state.uploading || !pdf}
              onClick={() => {
                if (!pdf) return;
                void uploadPdf(pdf).then((added) => {
                  if (!added) return;
                  setPdf(null);
                  if (pdfInput.current) pdfInput.current.value = "";
                });
              }}
            >
              <IconUpload className="size-4" aria-hidden="true" />
              {state.uploading ? "Adding…" : "Add PDF"}
            </Button>
          </div>
          <p className="mt-1.5 text-xs text-muted-foreground">
            The PDF is extracted in memory before the matter is sealed.
          </p>
          <p className="mt-2 text-xs text-muted-foreground">
            Answers search “{selected.title || selected.id}” (
            {selected.documents} {selected.documents === 1 ? "document" : "documents"}) as
            well as public law.
          </p>
        </>
      ) : null}

      {state.notice ? (
        <p className="mt-2 text-xs text-muted-foreground" role="status">
          {state.notice}
        </p>
      ) : null}

      {state.error ? (
        <div
          className="mt-2 flex items-start gap-1.5 text-xs text-destructive"
          role="alert"
        >
          {FailureIcon ? (
            <FailureIcon
              className="mt-0.5 size-3.5 shrink-0"
              aria-hidden="true"
            />
          ) : null}
          <div className="space-y-0.5">
            {copy ? <p className="font-medium">{copy.title}</p> : null}
            <p>{state.error}</p>
            {copy?.hint ? (
              <p className="text-destructive/80">{copy.hint}</p>
            ) : null}
          </div>
        </div>
      ) : null}
    </section>
  );
}
