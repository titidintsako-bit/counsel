#!/usr/bin/env bash
# Run a command with no network except loopback, to prove Counsel works air-gapped.
#
#   ./scripts/offline-check.sh curl -s http://127.0.0.1:3000/
#
# Uses a rootless network namespace (no sudo). The command runs only if external
# TCP is genuinely unreachable inside that namespace.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! unshare -Urn true 2>/dev/null; then
  echo "offline-check: rootless namespaces unavailable on this machine" >&2
  echo "offline-check: run the same command under 'sudo unshare -n' instead" >&2
  exit 2
fi

exec unshare -Urn bash "$here/offline-check-inner.sh" "$@"
