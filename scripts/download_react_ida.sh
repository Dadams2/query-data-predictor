#!/usr/bin/env bash
set -euo pipefail

# Downloads the REACT-IDA logs (Milo & Somech, KDD 2018): 56 cyber-security
# analysts' sessions over four Honeynet packet captures, read by
# query_data_predictor.react_ida_gonogo. The repository is free for academic
# use and is not redistributed here. Files are pinned to a commit and checked
# against their SHA-256.

if [[ $# -gt 0 && ( "$1" == "-h" || "$1" == "--help" ) ]]; then
  echo "Usage: $0"
  echo "Writes data/react_ida/{raw_datasets/1-4.tsv,session_repositories/{actions,displays}.tsv} (12 MB)."
  exit 0
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COMMIT="5ac970a8781435970eb51b48151e9c3cfed6c9a1"
BASE="https://raw.githubusercontent.com/TAU-DB/REACT-IDA-Recommendation-benchmark/$COMMIT"
DEST_DIR="$ROOT_DIR/data/react_ida"

FILES=(
  "raw_datasets/1.tsv d383596007c7f3ab030696e14a533dece1bd2bd9983ab2f0a7d41843f824ab2c"
  "raw_datasets/2.tsv 2b772a4d968da01beb678543945227322ba01ecb64a965c2170fad55f1b0c214"
  "raw_datasets/3.tsv c5c824ac9fd12a26fbaa911a933f03ea5c33182294b258d9947271d3f2a17198"
  "raw_datasets/4.tsv 36131a7d06752c366a7ebbf9ea3abedc2ff5958e37751b2eff338eb264e306d0"
  "session_repositories/actions.tsv 8a241c79d3e9a65536cbb708df22b4098e69e983e4812839b29e2773d3a00ec8"
  "session_repositories/displays.tsv 3008182105c4764ba9a85ba608dccaa1136bb4173afdd3448fa003d4ccff4ec7"
)

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | cut -d' ' -f1
  else
    shasum -a 256 "$1" | cut -d' ' -f1
  fi
}

for entry in "${FILES[@]}"; do
  read -r path sha <<<"$entry"
  dest="$DEST_DIR/$path"
  if [[ -f "$dest" && "$(sha256 "$dest")" == "$sha" ]]; then
    echo "Already present: $dest"
    continue
  fi
  mkdir -p "$(dirname "$dest")"
  tmp="$(mktemp "$dest.XXXXXX")"
  echo "Downloading $path"
  curl -fsSL -o "$tmp" "$BASE/$path"
  actual="$(sha256 "$tmp")"
  if [[ "$actual" != "$sha" ]]; then
    rm -f "$tmp"
    echo "Checksum mismatch for $path: expected $sha, got $actual" >&2
    exit 1
  fi
  mv "$tmp" "$dest"
  echo "Wrote $dest"
done
