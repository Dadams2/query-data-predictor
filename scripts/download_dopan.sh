#!/usr/bin/env bash
set -euo pipefail

# Downloads the DOPAN OLAP explorations (Djedaini, Chanson, Marcel et al.;
# github.com/Blobfish-LIFAT/IM-OLAP-Sessions): 32 MDX explorations of INSEE
# census cubes by MSc students, with each exploration's goal title, expertise
# grades and per-query expert "focus" labels. Only the logs, labels and cube
# schemas are unpacked; the fact data is not public. The repository has no
# licence file, so the data is not redistributed here. Read by
# query_data_predictor.logs_analysis.read_dopan.

if [[ $# -gt 0 && ( "$1" == "-h" || "$1" == "--help" ) ]]; then
  echo "Usage: $0"
  echo "Writes \$DATA_DIR/dopan/raw/IM-OLAP-Sessions-<commit>/data/{logs,labels,cubeSchemas} (13 MB download)."
  echo "DATA_DIR defaults to the repository's data/."
  exit 0
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${DATA_DIR:-$ROOT_DIR/data}"
COMMIT="e86085e047b41bb2b2b78f505e9fae368eafb3a0"
EXPECTED="3652fc7eda755ad110c897e5ecea7505712f5c8bbbcb833da272d6624eb1dce1"
bash "$ROOT_DIR/scripts/_gh_snapshot.sh" Blobfish-LIFAT/IM-OLAP-Sessions "$COMMIT" "$EXPECTED" "$DATA_DIR/dopan" \
  'README.md' 'data/logs/dopan/*' 'data/logs/dopan_converted/*' 'data/labels/dopan/*' 'data/cubeSchemas/DOPAN*'
