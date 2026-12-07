import { defineAction } from "@agent-native/core/action";
import { readAppStateForCurrentTab } from "@agent-native/core/application-state";
import { z } from "zod";
import manifest from "../app.manifest.js";

export default defineAction({
  description: "Read the current tab's route, active thread, selection, and dirty editor context.",
  schema: z.object({}),
  http: false,
  readOnly: true,
  mcpTool: true,
  run: async () => {
    const [navigation, selection, editor] = await Promise.all([
      readAppStateForCurrentTab("navigation"),
      readAppStateForCurrentTab("selection"),
      readAppStateForCurrentTab("editor"),
    ]);
    const threadId = navigation?.threadId;
    const focusedEntity = typeof threadId === "string" ? { type: "thread", id: threadId } : null;
    const selectionIds = Array.isArray(selection?.ids)
      ? selection.ids.filter((id): id is string => typeof id === "string").slice(0, 50)
      : [];
    return {
      route: typeof navigation?.path === "string" ? navigation.path : "",
      view: typeof navigation?.view === "string" ? navigation.view : "unknown",
      title: manifest.displayName,
      activeFilters: {},
      selection: selectionIds,
      visibleItems: focusedEntity ? [focusedEntity] : [],
      ...(editor ? { liveDraft: { dirty: editor.dirty === true } } : {}),
      ...(typeof editor?.userEditedSince === "number" || typeof editor?.userEditedSince === "string"
        ? { userEditedSince: editor.userEditedSince }
        : {}),
      navigation,
    };
  },
});
