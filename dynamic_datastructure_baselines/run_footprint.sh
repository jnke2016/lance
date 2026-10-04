#!/usr/bin/env bash
#
# Resident bytes after build, every baseline, R-MAT and real world.
#
# Each baseline binary prints the one FOOTPRINT line described in
# LANCE/cpp/tests/benchmarks/footprint_report.h, so a sweep is a concatenation
# of their stdout and nothing here has to know what any of them measured.
#
#   ./run_footprint.sh                          # R-MAT s22..s27
#   ./run_footprint.sh --scales "22 24 26"
#   ./run_footprint.sh --graphs /path/to/datasets   # every file in a directory
#
# Real-world graphs need no preparation: the loader detects Matrix Market,
# SNAP edge lists, temporal edge lists and gzip from the content. Drop the
# files in a directory and point --graphs at it.

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="${ROOT}/LANCE/cpp/build/gtests"
[ -d "${BIN}" ] || BIN="${ROOT}/LANCE/cpp/build"

SCALES="22 23 24 25 26 27"
EDGE_FACTOR=16
GRAPH_DIR=""
DEVICE="${CUDA_VISIBLE_DEVICES:-0}"
OUT=""

while [ $# -gt 0 ]; do
  case "$1" in
    --scales)      SCALES="$2"; shift 2 ;;
    --edge_factor) EDGE_FACTOR="$2"; shift 2 ;;
    --graphs)      GRAPH_DIR="$2"; shift 2 ;;
    --device)      DEVICE="$2"; shift 2 ;;
    --out)         OUT="$2"; shift 2 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done

# Whichever baselines have been ported. Absent ones are skipped, not an error,
# so the sweep is runnable from the first baseline onwards.
BENCHES="MOLT_FOOTPRINT_BENCH HORNET_FOOTPRINT_BENCH CUSTINGER_FOOTPRINT_BENCH
         FAIMGRAPH_FOOTPRINT_BENCH GUNROCK_FOOTPRINT_BENCH
         GPMA_FOOTPRINT_BENCH LPMA_FOOTPRINT_BENCH"

run() {
  local exe="$1"; shift
  [ -x "${exe}" ] || return 0
  ( cd "$(dirname "${exe}")" && LD_PRELOAD="$(dirname "${exe}")/libcugraph.so" "${exe}" "$@" )
}

emit() {
  for b in ${BENCHES}; do
    run "${BIN}/${b}" --device "${DEVICE}" "$@"
  done
}

{
  echo "# $(date -Is)  device=${DEVICE}  $(nvidia-smi --query-gpu=name --format=csv,noheader -i "${DEVICE}" 2>/dev/null)"
  for s in ${SCALES}; do
    emit --rmat_scale "${s}" --rmat_edge_factor "${EDGE_FACTOR}"
  done
  if [ -n "${GRAPH_DIR}" ]; then
    for f in "${GRAPH_DIR}"/*; do
      [ -f "${f}" ] || continue
      # NOTE 2026-10-03: it-* left out for now; it will be run later.
      case "$(basename "${f}")" in it-*) continue ;; esac
      emit --file "${f}"
    done
  fi
} | if [ -n "${OUT}" ]; then tee "${OUT}"; else cat; fi
