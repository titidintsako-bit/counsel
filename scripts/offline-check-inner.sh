#!/usr/bin/env bash
# Inside the isolated network namespace: bring up loopback, prove there is no
# outbound connectivity, then run the requested command.
set -euo pipefail

ip link set lo up 2>/dev/null || ifconfig lo up 2>/dev/null || true

# A real TCP attempt, not DNS: nscd answers name lookups from a cache held on a
# unix socket, so getent "succeeds" even with no network at all.
if (exec 3<>/dev/tcp/1.1.1.1/443) 2>/dev/null; then
  echo "offline-check: FAILED - outbound TCP succeeded inside the namespace" >&2
  exit 3
fi

echo "offline-check: network isolated (loopback only)"
exec "$@"
