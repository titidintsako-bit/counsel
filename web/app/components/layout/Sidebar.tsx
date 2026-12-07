import {
  IconEdit,
  IconLayoutSidebarLeftCollapse,
  IconLayoutSidebarLeftExpand,
  IconTrash,
} from "@tabler/icons-react";
import { useSyncExternalStore } from "react";
import { Link, useLocation, useNavigate } from "react-router";

import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { APP_TITLE } from "@/lib/app-config";
import { chatThreadPath, NEW_CHAT_PATH, threadIdFromPath } from "@/lib/chat-paths";
import {
  deleteThread,
  getVersion,
  listThreads,
  subscribe,
} from "@/lib/counsel-threads";
import { cn } from "@/lib/utils";

interface SidebarProps {
  collapsed?: boolean;
  collapsible?: boolean;
  onCollapsedChange?: (collapsed: boolean) => void;
}

/**
 * Counsel's sidebar: the ask surface's threads and a new-question button.
 * The scaffold's agent, database, extensions, settings and team pages are
 * gone, so there is nothing else to navigate to.
 */
export function Sidebar({
  collapsed = false,
  collapsible = true,
  onCollapsedChange,
}: SidebarProps) {
  const navigate = useNavigate();
  const { pathname } = useLocation();
  useSyncExternalStore(subscribe, getVersion, getVersion);

  const activeThreadId = threadIdFromPath(pathname);
  const threads = listThreads();
  const isCollapsed = collapsed;
  const ToggleIcon = isCollapsed
    ? IconLayoutSidebarLeftExpand
    : IconLayoutSidebarLeftCollapse;

  const newQuestionButton = (
    <button
      type="button"
      onClick={() => navigate(NEW_CHAT_PATH)}
      className={cn(
        "flex items-center text-sidebar-accent-foreground transition-colors hover:bg-sidebar-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sidebar-ring",
        isCollapsed
          ? "size-8 justify-center rounded-md"
          : "h-8 w-full gap-3 rounded-lg px-3 text-sm font-medium",
      )}
      aria-label={isCollapsed ? "New question" : undefined}
    >
      <IconEdit className="size-4 shrink-0" strokeWidth={1.8} />
      <span className={isCollapsed ? "sr-only" : "truncate"}>New question</span>
    </button>
  );

  return (
    <aside
      data-collapsed={isCollapsed ? "true" : "false"}
      className={cn(
        "flex h-full min-w-0 shrink-0 flex-col overflow-hidden border-e border-sidebar-border bg-sidebar text-sidebar-foreground transition-[width] duration-200 ease-out",
        isCollapsed ? "w-12" : "w-full",
      )}
    >
      <div
        className={cn(
          "flex h-14 shrink-0 items-center",
          isCollapsed ? "justify-center px-1" : "gap-1 px-3",
        )}
      >
        <Link
          to={NEW_CHAT_PATH}
          className="flex min-w-0 flex-1 items-center rounded outline-none focus-visible:ring-2 focus-visible:ring-sidebar-ring"
        >
          <span
            className={cn(
              "truncate text-sm font-semibold text-sidebar-accent-foreground",
              isCollapsed && "sr-only",
            )}
          >
            {APP_TITLE}
          </span>
        </Link>
      </div>

      <nav
        aria-label="Threads"
        className={cn(
          "flex min-h-0 flex-1 flex-col overflow-y-auto",
          isCollapsed ? "items-center gap-1 px-1 py-2" : "gap-1 px-2 py-1",
        )}
      >
        {isCollapsed ? (
          <Tooltip>
            <TooltipTrigger asChild>{newQuestionButton}</TooltipTrigger>
            <TooltipContent side="right">New question</TooltipContent>
          </Tooltip>
        ) : (
          newQuestionButton
        )}

        <ul className={cn("mt-2 flex flex-col gap-0.5", isCollapsed && "hidden")}>
          {threads.map((thread) => {
            const active = thread.id === activeThreadId;
            return (
              <li key={thread.id} className="group flex items-center gap-1">
                <Link
                  to={chatThreadPath(thread.id)}
                  aria-current={active ? "page" : undefined}
                  className={cn(
                    "min-w-0 flex-1 truncate rounded-lg px-3 py-1.5 text-sm text-sidebar-foreground transition-colors hover:bg-sidebar-accent",
                    active && "bg-sidebar-accent text-sidebar-accent-foreground",
                  )}
                >
                  {thread.title || "New question"}
                </Link>
                <button
                  type="button"
                  onClick={() => {
                    deleteThread(thread.id);
                    if (active) navigate(NEW_CHAT_PATH);
                  }}
                  aria-label={`Delete ${thread.title || "question"}`}
                  className="flex size-7 shrink-0 items-center justify-center rounded-md text-muted-foreground opacity-0 transition-opacity hover:bg-sidebar-accent hover:text-destructive focus-visible:opacity-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sidebar-ring group-hover:opacity-100"
                >
                  <IconTrash className="size-3.5" strokeWidth={1.8} />
                </button>
              </li>
            );
          })}
        </ul>
      </nav>

      {collapsible ? (
        <div className="mt-auto shrink-0 border-t border-sidebar-border p-2">
          <Tooltip>
            <TooltipTrigger asChild>
              <button
                type="button"
                onClick={() => onCollapsedChange?.(!isCollapsed)}
                className={cn(
                  "flex size-8 items-center justify-center rounded-md text-sidebar-foreground transition-colors hover:bg-sidebar-accent hover:text-sidebar-accent-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sidebar-ring",
                  !isCollapsed && "ms-auto",
                )}
                aria-label={
                  isCollapsed ? "Expand sidebar" : "Collapse sidebar"
                }
              >
                <ToggleIcon className="size-4" strokeWidth={1.8} />
              </button>
            </TooltipTrigger>
            <TooltipContent side="right">
              {isCollapsed ? "Expand sidebar" : "Collapse sidebar"}
            </TooltipContent>
          </Tooltip>
        </div>
      ) : null}
    </aside>
  );
}
