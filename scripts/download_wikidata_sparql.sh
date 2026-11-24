#!/usr/bin/env bash
set -euo pipefail

# Downloads organic (human) Wikidata SPARQL query logs (Malyshev et al., ISWC 2018;
# iccl.inf.tu-dresden.de/web/Wikidata_SPARQL_Logs/en, CC0 1.0), published by TU Dresden
# and Wikimedia on analytics.wikimedia.org. Only the organic file of interval 1
# (2017-06-12 to 2017-07-09, 192,330 queries) is fetched by default: it alone yields more
# than 10,000 query streaks with at least 3 queries. Pass interval numbers (1-7) for more.

BASE="https://analytics.wikimedia.org/datasets/one-off/wikidata/sparql_query_logs"
declare -A NAME=(
  [1]="2017-06-12_2017-07-09" [2]="2017-07-10_2017-08-06" [3]="2017-08-07_2017-09-03"
  [4]="2017-12-03_2017-12-30" [5]="2018-01-01_2018-01-28" [6]="2018-01-29_2018-02-25"
  [7]="2018-02-26_2018-03-25"
)
# Checksums computed on download (2026-11-24); the release publishes none.
declare -A EXPECTED=(
  [1]="1cf943c70530264d599d66a1fe15ea8eb670c548112e65bfa0702fc2db1cc5cf"
)

if [[ $# -gt 0 && ( "$1" == "-h" || "$1" == "--help" ) ]]; then
  echo "Usage: $0 [interval ...]   (default: 1)"
  echo "Writes data/wikidata_sparql/raw/<interval>_organic.tsv.gz (6-19 MB each)."
  exit 0
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST_DIR="$ROOT_DIR/data/wikidata_sparql/raw"
intervals=("${@:-1}")

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | cut -d' ' -f1
  else
    shasum -a 256 "$1" | cut -d' ' -f1
  fi
}

mkdir -p "$DEST_DIR"
for i in "${intervals[@]}"; do
  n="${NAME[$i]:?unknown interval $i}"
  f="$DEST_DIR/${n}_organic.tsv.gz"
  if [[ ! -f "$f" ]]; then
    echo "Downloading $BASE/$n/${n}_organic.tsv.gz"
    curl -fSL -o "$f.part" "$BASE/$n/${n}_organic.tsv.gz"
    mv "$f.part" "$f"
  fi
  actual="$(sha256 "$f")"
  if [[ -n "${EXPECTED[$i]:-}" ]]; then
    if [[ "$actual" != "${EXPECTED[$i]}" ]]; then
      echo "Checksum mismatch for $f: expected ${EXPECTED[$i]}, got $actual" >&2
      exit 1
    fi
  else
    echo "No pinned checksum for interval $i; got $actual"
  fi
done
echo "Wrote $DEST_DIR"
