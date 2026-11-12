#!/usr/bin/env bash
set -euo pipefail

# Downloads the 2019 search and interaction log of the Research Data Australia
# data catalogue (zenodo.org/records/6133000, CC-BY-4.0): sessionised search
# queries, facet filters and record views, plus a record id -> title/subject map.

if [[ $# -gt 0 && ( "$1" == "-h" || "$1" == "--help" ) ]]; then
  echo "Usage: $0"
  echo "Writes data/rda2019/ (210 MB)."
  exit 0
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE="https://zenodo.org/api/records/6133000/files"
DEST_DIR="$ROOT_DIR/data/rda2019"
declare -A EXPECTED=(
  [2019_search_log_sessioned.txt]="d6bdc593a213f82fcae68f266fdc96aa87f66d504ce9587e15bde20a97965446"
  [id_to_title_subject.csv]="49144521c6a33763d80ffd9a663374e4a0608909a8f3a7f5267694f1f1ef3768"
)

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | cut -d' ' -f1
  else
    shasum -a 256 "$1" | cut -d' ' -f1
  fi
}

mkdir -p "$DEST_DIR"
for f in "${!EXPECTED[@]}"; do
  if [[ ! -f "$DEST_DIR/$f" ]]; then
    echo "Downloading $BASE/$f/content"
    curl -fSL -o "$DEST_DIR/$f.part" "$BASE/$f/content"
    mv "$DEST_DIR/$f.part" "$DEST_DIR/$f"
  fi
  actual="$(sha256 "$DEST_DIR/$f")"
  if [[ "$actual" != "${EXPECTED[$f]}" ]]; then
    echo "Checksum mismatch for $f: expected ${EXPECTED[$f]}, got $actual" >&2
    exit 1
  fi
done
echo "Wrote $DEST_DIR"
