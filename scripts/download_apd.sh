#!/usr/bin/env bash
set -euo pipefail

# Downloads the Analytic Provenance Datasets (Mohseni, Pachuilo, Nirjhar,
# Linder, Pena, Ragan, arXiv:1801.05076), linked from
# cise.ufl.edu/~eragan/provenance-datasets.html: interaction logs and
# think-aloud transcripts from 24 text-analysis sessions over three VAST
# Challenge scenarios, plus processed eye and mouse data from a cyber-analysis
# study. Free for research with acknowledgement.

if [[ $# -gt 0 && ( "$1" == "-h" || "$1" == "--help" ) ]]; then
  echo "Usage: $0"
  echo "Writes data/apd/raw/{text,cyber}/ (26 MB of zips)."
  exit 0
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DRIVE="https://drive.usercontent.google.com/download?export=download&id="
DEST_DIR="$ROOT_DIR/data/apd"
declare -A IDS=(
  [Text_Intelligence_Dataset.zip]="17zI7ZUpAe-EPgSZ2dCkqhk8kRMKIT--F"
  [Cyber_Analysis_Dataset.zip]="1UH2qLti6FJgjXcgpuNpS4Yp1behwC7r3"
)
declare -A EXPECTED=(
  [Text_Intelligence_Dataset.zip]="ceb7495b46f1a2033c00b5d093c31e2f4173e3825887c07ba59fe404fd34467f"
  [Cyber_Analysis_Dataset.zip]="228a49b540ac7c357e0c2f206d04a683c16b72f750187198eb5b9c46f7727dbf"
)
declare -A SUBDIR=(
  [Text_Intelligence_Dataset.zip]="text"
  [Cyber_Analysis_Dataset.zip]="cyber"
)

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | cut -d' ' -f1
  else
    shasum -a 256 "$1" | cut -d' ' -f1
  fi
}

mkdir -p "$DEST_DIR"
for f in "${!IDS[@]}"; do
  if [[ ! -f "$DEST_DIR/$f" ]]; then
    curl -fSL -o "$DEST_DIR/$f.part" "$DRIVE${IDS[$f]}"
    mv "$DEST_DIR/$f.part" "$DEST_DIR/$f"
  fi
  actual="$(sha256 "$DEST_DIR/$f")"
  if [[ "$actual" != "${EXPECTED[$f]}" ]]; then
    echo "Checksum mismatch for $f: expected ${EXPECTED[$f]}, got $actual" >&2
    exit 1
  fi
  mkdir -p "$DEST_DIR/raw/${SUBDIR[$f]}"
  unzip -q -o "$DEST_DIR/$f" -d "$DEST_DIR/raw/${SUBDIR[$f]}"
done
echo "Wrote $DEST_DIR/raw"
