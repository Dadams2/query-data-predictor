#!/usr/bin/env bash
set -euo pipefail

# Downloads the Exploratory Search Workflows collection (Lissandrini, Prando,
# Silvello, J. Web Semantics 2025; zenodo.org/records/7913378, CC-BY-4.0):
# SPARQL query logs over Wikidata from students solving multi-step exploratory
# tasks, with per-step ground-truth answers.

if [[ $# -gt 0 && ( "$1" == "-h" || "$1" == "--help" ) ]]; then
  echo "Usage: $0"
  echo "Writes data/esw/esw.zip (32 MB) and unpacks it into data/esw/raw/."
  exit 0
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
URL="https://zenodo.org/api/records/7913378/files/esw.zip/content"
EXPECTED="d382066ae5b265418dca492a15ce434500f4b864e6c14f429bae06c621a90567"
DEST_DIR="$ROOT_DIR/data/esw"
OUT="$DEST_DIR/esw.zip"

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | cut -d' ' -f1
  else
    shasum -a 256 "$1" | cut -d' ' -f1
  fi
}

mkdir -p "$DEST_DIR"
if [[ ! -f "$OUT" ]]; then
  echo "Downloading $URL"
  curl -fSL -o "$OUT.part" "$URL"
  mv "$OUT.part" "$OUT"
fi
actual="$(sha256 "$OUT")"
if [[ "$actual" != "$EXPECTED" ]]; then
  echo "Checksum mismatch: expected $EXPECTED, got $actual" >&2
  exit 1
fi
mkdir -p "$DEST_DIR/raw"
unzip -q -o "$OUT" -d "$DEST_DIR/raw"
echo "Wrote $DEST_DIR/raw/esw"
