#!/usr/bin/env bash
set -euo pipefail

# Downloads CoSQL 1.0 (Yu et al., EMNLP 2019; yale-lily.github.io/cosql, CC BY-SA 4.0):
# Wizard-of-Oz text-to-SQL dialogues (train and dev) with the SQL run at each turn, turn times,
# the crowdworker goals and the Spider SQLite databases.
# The official link is a Google Drive file.

if [[ $# -gt 0 && ( "$1" == "-h" || "$1" == "--help" ) ]]; then
  echo "Usage: $0"
  echo "Writes data/cosql/cosql_dataset.zip (105 MB) and unpacks it into data/cosql/raw/ (930 MB)."
  exit 0
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
URL="https://drive.usercontent.google.com/download?id=1Y3ydpFiQQ3FC0bzdfy3groV95O_f1nXF&export=download&confirm=t"
EXPECTED="0d6fc424ea914fcbb6728055b847685acc854e16c034b7831c4937bfe18d53bf"
DEST_DIR="$ROOT_DIR/data/cosql"
OUT="$DEST_DIR/cosql_dataset.zip"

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
unzip -q -o "$OUT" -x '__MACOSX/*' -d "$DEST_DIR/raw"
echo "Wrote $DEST_DIR/raw/cosql_dataset"
