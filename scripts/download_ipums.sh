#!/usr/bin/env bash
set -euo pipefail

# Downloads the IPUMS OLAP student sessions (bundled, unattributed, in
# github.com/Blobfish-LIFAT/IM-OLAP-Sessions): 215 sessions over an IPUMS
# census cube by students of five courses (2012-2014), each answering one of
# a set of numbered questions and naming its "representative query". The
# microdata is not included (IPUMS requires registration). The repository has
# no licence file, so the data is not redistributed here. Read by
# query_data_predictor.logs_analysis.read_ipums.

if [[ $# -gt 0 && ( "$1" == "-h" || "$1" == "--help" ) ]]; then
  echo "Usage: $0"
  echo "Writes \$DATA_DIR/ipums/raw/IM-OLAP-Sessions-<commit>/data/{logs/ipums,cubeSchemas/ipums.xml} (13 MB download)."
  echo "DATA_DIR defaults to the repository's data/."
  exit 0
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${DATA_DIR:-$ROOT_DIR/data}"
COMMIT="e86085e047b41bb2b2b78f505e9fae368eafb3a0"
EXPECTED="3652fc7eda755ad110c897e5ecea7505712f5c8bbbcb833da272d6624eb1dce1"
bash "$ROOT_DIR/scripts/_gh_snapshot.sh" Blobfish-LIFAT/IM-OLAP-Sessions "$COMMIT" "$EXPECTED" "$DATA_DIR/ipums" \
  'README.md' 'data/logs/ipums/*' 'data/cubeSchemas/ipums.xml'
