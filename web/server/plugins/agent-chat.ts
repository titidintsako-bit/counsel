import { getOrgContext } from "@agent-native/core/org";
import {
  createAgentChatPlugin,
  loadActionsFromStaticRegistry,
} from "@agent-native/core/server";

import actionsRegistry from "../../.generated/actions-registry.js";
import {
  searchConversationReferences,
  validateConversationReferences,
} from "../lib/composer-references.js";

// Only tools the first turn genuinely needs. Everything else stays reachable
// through `tool-search`, which the framework lists in the Tool index, so a
// deferred tool costs a name in the prompt instead of a full JSON schema.
// The first-turn prompt is measured in `docs/PROMPT_BUDGET.md`.
const INITIAL_TOOL_NAMES = ["view-screen", "ask-question"];

export default createAgentChatPlugin({
  appId: "web",
  mentionProviders: {
    chats: {
      label: "composerSources.group",
      search: searchConversationReferences,
    },
  },
  prepareRequest: async ({ references }) => {
    await validateConversationReferences(references);
  },
  // Counsel needs no framework tool groups: no sharing, review, history,
  // feature flags, automation, docs, email, org admin, database access, or
  // provider/model management. Disabling a group removes it from the agent
  // tool surface only; its HTTP routes keep working, so the UI and the
  // `manage-agent-engine` curl in the README are unaffected. `contextXray`
  // stays on because it is how the prompt is measured.
  frameworkTools: {
    database: "off",
    chat: false,
    sharing: false,
    review: false,
    history: false,
    featureFlags: false,
    launchDarkly: false,
    labs: false,
    localization: false,
    audit: false,
    userProfile: false,
    automation: false,
    docs: false,
    resources: false,
    browserSessions: false,
    web: false,
    workspaceApps: false,
    email: false,
    emailCatalog: false,
    workspaceUserGroups: false,
    orgServiceTokens: false,
    orgAdministration: false,
  },
  actions: loadActionsFromStaticRegistry(actionsRegistry),
  mcp: { connectorCatalog: [], appApprovalPage: true },
  initialToolNames: INITIAL_TOOL_NAMES,
  resolveOrgId: async (event) => (await getOrgContext(event)).orgId,
  systemPrompt: `You are the Chat app agent.

This is a minimal chat-first Agent-Native app. The chat is the product surface, and actions are the contract shared by chat, UI, HTTP, MCP, A2A, and CLI.

Use actions as the source of truth. Start by inspecting the current screen when context matters. When the user asks to extend this app, keep the change small and agent-native: add or update actions, expose useful UI, and keep application state/navigation visible to the agent.`,
});
