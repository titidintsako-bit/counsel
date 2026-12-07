import { useT } from "@agent-native/core/client/i18n";
import { useEffect, useState } from "react";
import { useLocation } from "react-router";

import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetTitle,
} from "@/components/ui/sheet";
import { APP_TITLE } from "@/lib/app-config";

import { MobileAppBar } from "./MobileAppBar";
import { Sidebar } from "./Sidebar";

interface LayoutProps {
  children: React.ReactNode;
}

const SIDEBAR_COLLAPSE_KEY = "counsel.sidebar.collapsed";

/**
 * The app shell Counsel needs: a thread sidebar and one bar on phones. The
 * scaffold's agent inspector, settings chrome and route-specific toolbars are
 * gone, because the ask surface is the only page.
 */
export function Layout({ children }: LayoutProps) {
  const { pathname } = useLocation();
  const t = useT();
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);

  useEffect(() => {
    setMobileSidebarOpen(false);
  }, [pathname]);

  useEffect(() => {
    try {
      setSidebarCollapsed(
        window.localStorage.getItem(SIDEBAR_COLLAPSE_KEY) === "1",
      );
    } catch {
      // Ignore storage access errors; the default expanded state still works.
    }
  }, []);

  useEffect(() => {
    try {
      window.localStorage.setItem(
        SIDEBAR_COLLAPSE_KEY,
        sidebarCollapsed ? "1" : "0",
      );
    } catch {
      // Ignore storage access errors.
    }
  }, [sidebarCollapsed]);

  return (
    <div className="agent-layout-shell chat-layout-shell flex h-screen w-full overflow-hidden bg-background text-foreground">
      <div
        data-collapsed={sidebarCollapsed ? "true" : "false"}
        className="agent-layout-left-drawer hidden md:block"
      >
        <Sidebar
          collapsed={sidebarCollapsed}
          onCollapsedChange={setSidebarCollapsed}
        />
      </div>
      <Sheet open={mobileSidebarOpen} onOpenChange={setMobileSidebarOpen}>
        <SheetContent side="left" className="w-[var(--chat-sidebar-width)] p-0">
          <SheetTitle className="sr-only">
            {t("navigation.navigation")}
          </SheetTitle>
          <SheetDescription className="sr-only">
            {t("navigation.navigationDescription")}
          </SheetDescription>
          <Sidebar collapsed={false} collapsible={false} />
        </SheetContent>
      </Sheet>
      <div
        data-agent-chat-canvas="true"
        className="agent-layout-main-surface flex min-w-0 flex-1 overflow-hidden"
      >
        <div className="flex h-full min-w-0 flex-1 flex-col overflow-hidden">
          <MobileAppBar
            className="md:hidden"
            onOpenNavigation={() => setMobileSidebarOpen(true)}
            title={APP_TITLE}
          />
          <main className="agent-native-app-main min-w-0 flex-1 overflow-y-auto overscroll-contain">
            {children}
          </main>
        </div>
      </div>
    </div>
  );
}
