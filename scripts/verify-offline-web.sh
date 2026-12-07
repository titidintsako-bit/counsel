#!/usr/bin/env bash
# Boot the agent-native app with no network, prove it serves, prove PGlite
# initialised, then shut it down. Run through scripts/offline-check.sh so this
# executes inside an isolated network namespace.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$here/../web"

export DATABASE_URL="pglite:./data/pglite-offline"
export AUTH_DISABLED=true
export DO_NOT_TRACK=1
export AGENT_NATIVE_TELEMETRY_DISABLED=1

rm -rf data/pglite-offline
pnpm exec agent-native dev --host 127.0.0.1 --port 3101 --strictPort > ../.web-offline.log 2>&1 &
pid=$!
trap 'kill $pid 2>/dev/null || true' EXIT

code=000
for _ in $(seq 1 80); do
  code=$(curl -s -o /tmp/counsel-offline.html -w "%{http_code}" --max-time 5 \
    http://127.0.0.1:3101/ 2>/dev/null || true)
  [ "$code" = "200" ] && break
  sleep 3
done

echo "offline HTTP status: $code"
echo "offline bytes: $(wc -c < /tmp/counsel-offline.html 2>/dev/null || echo 0)"
if [ "$code" != "200" ]; then
  tail -20 ../.web-offline.log
  exit 1
fi

grep -o "<title>[^<]*</title>" /tmp/counsel-offline.html 2>/dev/null || true

if [ -d data/pglite-offline ]; then
  echo "pglite: initialised with no network ($(du -sh data/pglite-offline | cut -f1))"
else
  echo "pglite: MISSING"
  exit 1
fi

echo "offline boot: OK"
