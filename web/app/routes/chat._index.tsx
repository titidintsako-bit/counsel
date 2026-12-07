import CounselAsk from "@/components/counsel/CounselAsk";

export { meta } from "@/lib/chat-meta";

// A new question opens here; ask() creates its thread and moves to /chat/<id>.
export default function NewChatRoute() {
  return <CounselAsk />;
}
