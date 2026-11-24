#!/usr/bin/env bash
set -euo pipefail

# Downloads the Tableau interaction logs of Battle & Heer, "Characterizing
# Exploratory Visual Analysis" (EuroVis 2019;
# github.com/leibatt/characterizing-eva-tableau): 192 task sessions (48
# participants, one of three datasets each, tasks t1-t4) with task answers and the goal
# attribute sets per task. Only the data files (csv, json) are unpacked, not
# the analysis code. The repository has no licence file, so the data is not
# redistributed here. Read by query_data_predictor.logs_analysis.read_tableau.

if [[ $# -gt 0 && ( "$1" == "-h" || "$1" == "--help" ) ]]; then
  echo "Usage: $0"
  echo "Writes \$DATA_DIR/tableau/raw/characterizing-eva-tableau-<commit>/code/{*.csv,*.json} (2 MB download)."
  echo "DATA_DIR defaults to the repository's data/."
  exit 0
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${DATA_DIR:-$ROOT_DIR/data}"
COMMIT="9e22602d5dad86702f8c6889103c5e5f0a7e75ff"
EXPECTED="1cd1f002251f9a8f9cf73877320a02f6950ef28c9063050eaa676ed797ce11b6"
bash "$ROOT_DIR/scripts/_gh_snapshot.sh" leibatt/characterizing-eva-tableau "$COMMIT" "$EXPECTED" "$DATA_DIR/tableau" \
  'README.md' 'code/*.csv' 'code/*.json'
