#!/usr/bin/env bash
set -euo pipefail

# Downloads the SQLShare data release (Jain et al., SIGMOD 2016): 11,121 T-SQL
# statements from a hosted database service, with the users' uploaded tables,
# read by query_data_predictor.sqlshare. The release states no licence and asks
# to be cited, so it is not redistributed here. The first fetch records the
# archive's SHA-256 in data/sqlshare/SHA256; later fetches are checked against it.

if [[ $# -gt 0 && ( "$1" == "-h" || "$1" == "--help" ) ]]; then
  echo "Usage: $0"
  echo "Writes data/sqlshare/sqlshare_data_release1/{queries.txt,view_script.txt,data/...} (3.6 GB download)."
  exit 0
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
URL="https://shrquerylogs.s3.amazonaws.com/public/sqlshare_data_release1.zip"
DEST_DIR="$ROOT_DIR/data/sqlshare"
ZIP="$DEST_DIR/sqlshare_data_release1.zip"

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
if [[ -f "$DEST_DIR/SHA256" ]]; then
  expected="$(cat "$DEST_DIR/SHA256")"
  if [[ "$actual" != "$expected" ]]; then
    echo "Checksum mismatch: expected $expected, got $actual" >&2
    exit 1
  fi
else
  echo "$actual" > "$DEST_DIR/SHA256"
  echo "Recorded SHA-256 $actual"
fi
if [[ ! -f "$DEST_DIR/sqlshare_data_release1/queries.txt" ]]; then
  echo "Extracting"
  unzip -q -o "$ZIP" -d "$DEST_DIR"
fi
echo "Wrote $DEST_DIR/sqlshare_data_release1"
