import { useParams } from "react-router";

import CounselAsk from "@/components/counsel/CounselAsk";

export { meta } from "@/lib/chat-meta";

// The chat surface is Counsel's answering path: a turn goes to POST /v1/ask
// through the `ask` action, not to the agent engine. The thread id names the
// stored transcript that /chat created for the question.
export default function ChatThreadRoute() {
  const { threadId } = useParams();
  return threadId ? <CounselAsk threadId={threadId} /> : <CounselAsk />;
}
