import { APP_TITLE } from "./app-config";

export function meta() {
  return [
    { title: `${APP_TITLE} — answers with statute citations` },
    {
      name: "description",
      content:
        "Ask a question about the South African Constitution. Every answer is a quote verified against the stored statute, or an abstention.",
    },
    { property: "og:title", content: APP_TITLE },
  ];
}
