#!/usr/bin/env bash
set -euo pipefail

# Downloads SParC 1.0 (Yu et al., ACL 2019; yale-lily.github.io/sparc, CC BY-SA 4.0):
# multi-turn text-to-SQL question sequences (train and dev) with gold SQL per turn,
# and the Spider SQLite databases they run on. The official link is a Google Drive file.

if [[ $# -gt 0 && ( "$1" == "-h" || "$1" == "--help" ) ]]; then
  echo "Usage: $0"
  echo "Writes data/sparc/sparc.zip (99 MB) and unpacks it into data/sparc/raw/ (870 MB)."
  exit 0
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
URL="https://drive.usercontent.google.com/download?id=1Uu7NMHTR1tdQw1t7bAuM7OPU4LElVKfg&export=download&confirm=t"
EXPECTED="016f56bf64848301b32265f7c40fe1051dc7c70135f28e31cd9c5f544dbd995b"
DEST_DIR="$ROOT_DIR/data/sparc"
OUT="$DEST_DIR/sparc.zip"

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
echo "Wrote $DEST_DIR/raw/sparc"
