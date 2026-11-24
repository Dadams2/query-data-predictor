#!/usr/bin/env bash
set -euo pipefail

# Downloads the trivago RecSys Challenge 2019 session logs from a Kaggle mirror
# (kaggle.com/datasets/pranavmahajan725/trivagorecsyschallengedata2019). The
# official host (recsys.trivago.cloud) is offline; the original data required
# accepting trivago's terms, and the mirror lists its licence as "Unknown".
# Use it for internal feasibility only until the terms are settled with
# trivago. It is not redistributed here.
# Kaggle rebuilds its bundle zips, so the checksums are on the extracted CSVs.

if [[ $# -gt 0 && ( "$1" == "-h" || "$1" == "--help" ) ]]; then
  echo "Usage: $0"
  echo "Writes data/trivago2019/raw/{train,test,item_metadata}.csv (2.9 GB; 0.8 GB zip)."
  exit 0
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
URL="https://www.kaggle.com/api/v1/datasets/download/pranavmahajan725/trivagorecsyschallengedata2019"
DEST_DIR="$ROOT_DIR/data/trivago2019"
ZIP="$DEST_DIR/archive.zip"
declare -A EXPECTED=(
  [train.csv]="285f07abbc87ea22e608ce194ece7bcc1047926339e269bbf5b5fd477a120ee0"
  [test.csv]="f5917f91b3e83910f076e94804b86acf5ef56b2af482db1f195d4ebd5edd8432"
  [item_metadata.csv]="b1757ea4eded7475c84763391ef8cff00ba707590886b61f6a6c4f2f76979d2e"
)

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | cut -d' ' -f1
  else
    shasum -a 256 "$1" | cut -d' ' -f1
  fi
}

mkdir -p "$DEST_DIR/raw"
if [[ ! -f "$ZIP" ]]; then
  echo "Downloading $URL"
  curl -fSL -o "$ZIP.part" "$URL"
  mv "$ZIP.part" "$ZIP"
fi
for f in "${!EXPECTED[@]}"; do
  [[ -f "$DEST_DIR/raw/$f" ]] || unzip -q -o "$ZIP" "$f" -d "$DEST_DIR/raw"
  actual="$(sha256 "$DEST_DIR/raw/$f")"
  if [[ "$actual" != "${EXPECTED[$f]}" ]]; then
    echo "Checksum mismatch for $f: expected ${EXPECTED[$f]}, got $actual" >&2
    exit 1
  fi
done
echo "Wrote $DEST_DIR/raw"
