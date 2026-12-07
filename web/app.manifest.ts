export default {
  ...{
  "id": "web",
  "displayName": "Web",
  "aliases": [],
  "routing": {
    "domainSummary": "Ask a statute question; answers quote the law or abstain",
    "canonicalIntents": [
      "ask a question",
      "open a saved answer"
    ],
    "entityNouns": [
      "question"
    ],
    "negativeDisambiguators": []
  },
  "screens": {
    "defaultLandingScreen": "chat",
    "definitions": {
      "chat": {
        "show": {
          "route": "/chat"
        }
      },
      "thread": {
        "show": {
          "route": "/chat/:threadId",
          "params": {
            "type": "object",
            "properties": {
              "threadId": {
                "type": "string",
                "minLength": 1
              }
            },
            "required": [
              "threadId"
            ]
          }
        }
      }
    }
  },
  "entities": {
    "thread": {
      "show": "thread"
    }
  },
  "suggestableCapabilities": [],
  "guide": "Open a saved question by ID."
},
  viewPolicy: { background: "keep", query: "reveal", create: "reveal", navigate: "open" } as const,
};
