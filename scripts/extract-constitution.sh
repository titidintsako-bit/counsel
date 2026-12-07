#!/usr/bin/env bash
# Rebuild corpus/text/sa-constitution-1996.txt from the committed government PDF.
#
# The PDF is the authoritative publication; this script only extracts it, using
# `pdftotext -layout` (the mode that keeps a section number beside its text)
# and the page-furniture cleanup in counsel/extract.py. Run it with --fetch
# once to download the source; after that extraction needs no network.
set -euo pipefail
cd "$(dirname "$0")/.."

URL="https://www.justice.gov.za/legislation/constitution/SAConstitution-web-eng.pdf"
PDF="corpus/source/SAConstitution-web-eng.pdf"
OUT="corpus/text/sa-constitution-1996.txt"

if [ "${1:-}" = "--fetch" ]; then
  mkdir -p "$(dirname "$PDF")"
  curl -fsSL --max-time 120 -o "$PDF" "$URL"
fi

api/.venv/bin/python -m counsel.extract "$PDF" "$OUT"
