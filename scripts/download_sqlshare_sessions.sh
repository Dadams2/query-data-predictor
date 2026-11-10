#!/usr/bin/env bash
set -euo pipefail

# Downloads the timestamped SQLShare log used by Lai et al. (EDBT 2023,
# github.com/ey-l/Workload-Aware-SQL-Query-Recommendation-Using-Deep-Learning):
# 21,843 successful statements with owner, start and end time. The public
# release (download_sqlshare.sh) has none of these. The repository states no
# licence and the file holds owner emails, so it is not redistributed here.
# The file is a Git LFS object; its SHA-256 is the oid in the LFS pointer.

if [[ $# -gt 0 && ( "$1" == "-h" || "$1" == "--help" ) ]]; then
  echo "Usage: $0"
  echo "Writes data/sqlshare/lai2023/QueriesWithSession_parsed_v2.csv (20 MB)."
  exit 0
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
URL="https://media.githubusercontent.com/media/ey-l/Workload-Aware-SQL-Query-Recommendation-Using-Deep-Learning/HEAD/data/sqlshare/QueriesWithSession_parsed_v2.csv"
EXPECTED="97a02da153ec5a22db9f308fccc951ab38a7ac328b7771a6fa5cce25f6b666ee"
DEST_DIR="$ROOT_DIR/data/sqlshare/lai2023"
OUT="$DEST_DIR/QueriesWithSession_parsed_v2.csv"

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
echo "Wrote $OUT"
