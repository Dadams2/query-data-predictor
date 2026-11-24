#!/usr/bin/env bash
# Shared helper for download_{dopan,ipums,tableau}.sh: fetches a GitHub repository
# snapshot pinned to a commit, checks its SHA-256 and unpacks only the listed paths.
# Usage: _gh_snapshot.sh <owner/repo> <commit> <sha256> <dest_dir> <path-glob>...
set -euo pipefail
REPO="$1"; COMMIT="$2"; EXPECTED="$3"; DEST_DIR="$4"; shift 4
NAME="${REPO#*/}"
URL="https://codeload.github.com/$REPO/zip/$COMMIT"
ZIP="$DEST_DIR/$NAME-$COMMIT.zip"

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | cut -d' ' -f1
  else
    shasum -a 256 "$1" | cut -d' ' -f1
  fi
}

mkdir -p "$DEST_DIR"
if [[ ! -f "$ZIP" ]]; then
  echo "Downloading $URL"
  curl -fSL -o "$ZIP.part" "$URL"
  mv "$ZIP.part" "$ZIP"
fi
actual="$(sha256 "$ZIP")"
if [[ "$actual" != "$EXPECTED" ]]; then
  echo "Checksum mismatch: expected $EXPECTED, got $actual" >&2
  exit 1
fi
mkdir -p "$DEST_DIR/raw"
patterns=()
for p in "$@"; do patterns+=("$NAME-$COMMIT/$p"); done
unzip -q -o "$ZIP" "${patterns[@]}" -d "$DEST_DIR/raw"
echo "Wrote $DEST_DIR/raw/$NAME-$COMMIT"
