# Sourced by every stage script. Runs from the repo root, logs each step to logs/<name>.log.
# Set PYTHON to choose the interpreter (default: python on PATH).
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${PYTHON:-python}"
mkdir -p logs
# Output folders: some scripts write into them without creating them (in the original project they already existed).
mkdir -p data/derived results/phase0 results/phase1 results/phase2 results/phase3 results/phase4 results/phase7 results/phase8 results/final

run() {   # run <log name> <script> [args...]
  local log=$1; shift
  echo "$(date '+%H:%M:%S')  start  $*"
  if "$PY" "$@" > "logs/$log.log" 2>&1; then
    echo "$(date '+%H:%M:%S')  done   $1"
  else
    echo "FAILED: $*  (see logs/$log.log)"; exit 1
  fi
}
