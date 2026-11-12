#!/usr/bin/env bash
set -euo pipefail

# Downloads SUSS-16-17, the Sowiport User Search Sessions follow-up set
# (Sept 2016 - May 2017; 208,556 sessions, 3.4M log entries), from GESIS's
# GitLab (git.gesis.org/amur/SUSS-16-17). The repository states no licence;
# the original SUSS (2014-15, doi:10.7802/1380) is CC BY-NC-ND 4.0 and is
# served from GESIS's catalogue, which needs a browser download; put it in
# data/suss/suss_14_15/ by hand.

if [[ $# -gt 0 && ( "$1" == "-h" || "$1" == "--help" ) ]]; then
  echo "Usage: $0"
  echo "Writes data/suss/suss_16_17/ (67 MB zip; 624 MB csv)."
  exit 0
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE="https://git.gesis.org/amur/SUSS-16-17/-/raw/master"
EXPECTED="0a6ed10a22c5091a9821fe2ac70ab6962067193816dfa0374deac20121824fe2"
DEST_DIR="$ROOT_DIR/data/suss/suss_16_17"

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | cut -d' ' -f1
  else
    shasum -a 256 "$1" | cut -d' ' -f1
  fi
}

mkdir -p "$DEST_DIR"
for f in README.md 00-create-table.sql 01-load_data.sql action_mapping.csv table_description.csv suss_16_17.zip; do
  if [[ ! -f "$DEST_DIR/$f" ]]; then
    curl -fSL -o "$DEST_DIR/$f.part" "$BASE/$f"
    mv "$DEST_DIR/$f.part" "$DEST_DIR/$f"
  fi
done
actual="$(sha256 "$DEST_DIR/suss_16_17.zip")"
if [[ "$actual" != "$EXPECTED" ]]; then
  echo "Checksum mismatch: expected $EXPECTED, got $actual" >&2
  exit 1
fi
mkdir -p "$DEST_DIR/raw"
unzip -q -o "$DEST_DIR/suss_16_17.zip" -d "$DEST_DIR/raw"
echo "Wrote $DEST_DIR/raw/suss_16_17.csv"
