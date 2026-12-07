import { redirect } from "react-router";

import { NEW_CHAT_PATH } from "@/lib/chat-paths";

export function loader() {
  return redirect(NEW_CHAT_PATH);
}
