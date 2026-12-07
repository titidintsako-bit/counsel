import { fail } from "@agent-native/core/action";
import { createNavigateAction } from "@agent-native/core/command-navigation";
import manifest from "../app.manifest.js";

const screens = manifest.screens.definitions;
const fixedRoutes = Object.values(screens)
  .map(({ show }) => show.route)
  .filter((route) => !route.includes(":"));

const navigate = createNavigateAction({
  description: 'Queue a declared app screen or an app-local route. Supply intent: "open" for an explicit request to show a destination. Read view-screen to confirm the destination.',
  normalize: ({ path, view, threadId }) => {
    const thread = typeof threadId === "string" ? threadId.trim() : "";
    let route = path;
    if (!route && (view === "thread" || view === "chat") && thread) {
      route = screens.thread.show.route.replace(":threadId", encodeURIComponent(thread));
    }
    if (!route && view && Object.hasOwn(screens, view) && view !== "thread") {
      route = screens[view as keyof typeof screens].show.route;
    }
    if (
      !route ||
      (!fixedRoutes.includes(route) &&
        route !== "/" &&
        !(/^\/chat\/(?!\.{1,2}$)(?:[A-Za-z0-9_.!~*'()-]|%[A-Fa-f0-9]{2})+$/.test(route) &&
          new URL(route, "https://app.invalid").pathname === route))
    ) {
      fail("Choose a declared screen or an app-local chat thread route.", {
        errorCode: "invalid_navigation_target",
        statusCode: 400,
      });
    }
    return { path: route };
  },
  describeResult: ({ path }) => "Queued navigation to " + String(path) + ". Use view-screen to confirm it opened.",
});

export default { ...navigate, mcpTool: "search" as const };
