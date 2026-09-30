#!/usr/bin/env bash
#
# Point lookup through an insertion pipeline.
#
# Companion to ../../scan/scan_after_insertion, which measures enumeration on
# the same pipeline. Same container, same edge list, same baselines, same
# window plan; what differs is the operation. A lookup asks "is edge (u,v)
# present" and the seven systems answer it in three different ways, so the
# mechanism travels with every row: a bounded probe for LANCE and Gunrock, a
# descent plus a segment scan for the two PMAs, and a linear walk of a
# neighbour list for Hornet, cuSTINGER and faimGraph.
#
# THE QUERY SET IS THE EXPERIMENT. Three mixes and two draws, six cells per
# baseline per scale per percentage:
#
#   hits    every query is an edge the base graph holds
#   misses  every query is a pair absent from the base AND the whole batch
#   mixed   50/50, interleaved rather than concatenated
#
#   edge    a query's major is drawn from the edge list, so hubs dominate
#   vertex  drawn from the vertex set, so the degree-1 tail dominates
#
# The two draws reverse the ordering of the three scanning baselines, which is
# why neither is chosen on the reader's behalf.
#
#   ./run_lookup.sh                      # scales 24 and 25, the full grid
#   ./run_lookup.sh --scales 24
#   ./run_lookup.sh --pcts "0.1 1 10"
#   ./run_lookup.sh --mixes hits --draws edge
#   ./run_lookup.sh --only MOLT
#   ./run_lookup.sh --queries 262144
#   ./run_lookup.sh --graphs ../../../../real-world-datasets
#   ./run_lookup.sh --graphs DIR --scales ""   # datasets only
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOGS="${HERE}/logs"
# Three levels up from figure_script/<experiment>/<dir> is the repository root.
BUILD="$(cd "${HERE}/../../.." && pwd)/dynamic_datastructure_baselines/LANCE/cpp/build"
CONTAINER="${LANCE_CONTAINER:-}"
if [ -z "${CONTAINER}" ]; then
  echo "set LANCE_CONTAINER to the name of your container, e.g." >&2
  echo "  export LANCE_CONTAINER=my-container" >&2
  exit 2
fi
CONDA_ENV="${LANCE_CONDA_ENV:-ppopp-dynamic-graph}"

SCALES="24 25"
PCTS="0.1 1 10 40 80"
MIXES="hits misses mixed"
DRAWS="edge vertex"
WINDOWS=10
EDGE_FACTOR=16
QUERIES=1048576
ONLY=""
CAP=3600
# Real-world graphs, off unless --graphs points at a directory. The base is the
# whole file and the insertion batch is generated from its degree distribution;
# no extra flag is needed, the benchmark selects the draw from --file. See
# graph_source.h.
GRAPH_DIR=""

# LANCE runs with the flags every other LANCE measurement in this project
# uses. All three lookup modes are run and each emits its own row, because
# molt_lookup_mode_t is three trades rather than a tuning ladder: see the
# header on it in molt_probe.cuh.
LANCE_FLAGS="--inline_low_degree 1 --partition 1 --iceberg 1 --sector 1 --rmm_pool --lookup_mode all"

# Hornet once, scanning. It ships no way to sort a vertex's block: its only
# sorting entry points, getCSR and getCOO, flatten the graph into a fresh COO
# and sort that copy, so a searchable Hornet would mean rebuilding the graph
# after every window. See the README.
# Four devices, two baselines each except Gunrock, which runs alone because
# its slab pool is allocated eagerly at 8 GiB and would crowd a neighbour.
# Within a group the baselines run one after the other, never together, so a
# row is never measured on a device that is serving someone else.
declare -A GPU=( [MOLT]=0 [HORNET]=0 [GPMA]=1 [LPMA]=1 [CUSTINGER]=2 [FAIMGRAPH]=2 [GUNROCK]=3 )
GROUP0="MOLT HORNET"
GROUP1="GPMA LPMA"
GROUP2="CUSTINGER FAIMGRAPH"
GROUP3="GUNROCK"

while [ $# -gt 0 ]; do
  case "$1" in
    --scales)  SCALES="$2"; shift 2 ;;
    --pcts)    PCTS="$2"; shift 2 ;;
    --mixes)   MIXES="$2"; shift 2 ;;
    --draws)   DRAWS="$2"; shift 2 ;;
    --windows) WINDOWS="$2"; shift 2 ;;
    --queries) QUERIES="$2"; shift 2 ;;
    --only)    ONLY="$2"; shift 2 ;;
    --cap)     CAP="$2"; shift 2 ;;
    --graphs)  GRAPH_DIR="$2"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "${LOGS}"
STAMP="$(date +%Y%m%d_%H%M%S)"

# One token per graph. R-MAT first so the synthetic ladder is on the record
# before any dataset runs, and so an early abort still leaves the comparable
# rows on disk.
TARGETS=""
for s in ${SCALES}; do TARGETS="${TARGETS} rmat:${s}"; done
if [ -n "${GRAPH_DIR}" ]; then
  for f in "${GRAPH_DIR}"/*; do
    [ -f "${f}" ] || continue
    TARGETS="${TARGETS} file:${f}"
  done
fi
if [ -z "${TARGETS// /}" ]; then
  echo "nothing to run: --scales is empty and --graphs gave no files" >&2
  exit 2
fi

docker exec -e CUDA_VISIBLE_DEVICES=0 "${CONTAINER}" bash -lc "
  source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
  cd ${BUILD}
  cmake .. -GNinja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=ON > /dev/null
  ninja -j32 MOLT_LOOKUP_BENCH HORNET_LOOKUP_BENCH CUSTINGER_LOOKUP_BENCH \
             FAIMGRAPH_LOOKUP_BENCH GUNROCK_BIGPOOL_LOOKUP_BENCH \
             GPMA_LOOKUP_BENCH LPMA_LOOKUP_BENCH" || exit 1

# Gunrock's slab pool is a compile-time template argument, so its size cannot
# be a flag. It runs on GUNROCK_BIGPOOL_LOOKUP_BENCH, built with
# SLABHASH_LOG_NUM_MEM_BLOCKS=11 for an 8 GiB pool, at every scale rather than
# only the large ones, so all of its rows come from one build. Same choice and
# same size as the scan study, which measured it; see its README.
gunrock_bin() { echo "GUNROCK_BIGPOOL_LOOKUP_BENCH"; }

# A COLD GPU IS A SLOW GPU. The first kernel of a process pays for the clocks
# ramping from idle, and at these batch sizes a lookup is a few milliseconds,
# so a cold start is a large fraction of the measurement. Each baseline's own
# warm-up pass inside its windows removes the cache effect but not the clock
# ramp, because that is per device and not per structure. So one short real
# workload is run on the device first, at a scale small enough to cost
# seconds, and its output is discarded.
warm_up() {
  local dev="$1"
  docker exec -e CUDA_VISIBLE_DEVICES="${dev}" "${CONTAINER}" bash -lc "
    source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
    cd ${BUILD}
    export LD_PRELOAD=${BUILD}/libcugraph.so
    timeout 300 ./MOLT_LOOKUP_BENCH --rmat_scale 20 --rmat_edge_factor 16 \
      --pcts 1 --windows 2 --queries 65536 ${LANCE_FLAGS}" > /dev/null 2>&1
}

run_group() {
  local dev="$1"; shift
  local baselines="$*"
  for b in ${baselines}; do
    [ -n "${ONLY}" ] && [ "${ONLY}" != "${b}" ] && continue

    # Per baseline, not per group: a baseline that follows a long-running one
    # starts on a device whose clocks have already dropped back.
    warm_up "${dev}"

    for t in ${TARGETS}; do
      # One token, two shapes: R-MAT takes a scale and an edge factor, a file
      # takes a path. The tag names the log; collect.py keys on the graph=
      # field the benchmark prints rather than on this.
      local graph_args tag
      case "${t}" in
        rmat:*)
          local s="${t#rmat:}"
          graph_args="--rmat_scale ${s} --rmat_edge_factor ${EDGE_FACTOR}"
          tag="s${s}"
          ;;
        file:*)
          local f="${t#file:}"
          graph_args="--file ${f}"
          tag="$(basename "${f}")"
          ;;
      esac

      for p in ${PCTS}; do
        for mx in ${MIXES}; do
          for dr in ${DRAWS}; do
            local log="${LOGS}/${b}_${tag}_p${p}_${mx}_${dr}_${STAMP}.log"
            {
              echo "# $(date -Is) baseline=${b} graph=${tag} pct=${p} mix=${mx} draw=${dr}" \
                   "windows=${WINDOWS} queries=${QUERIES} device=${dev}"
            } > "${log}"
            if [ "${b}" = "MOLT" ]; then
              docker exec -e CUDA_VISIBLE_DEVICES="${dev}" "${CONTAINER}" bash -lc "
                source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
                cd ${BUILD}
                export LD_PRELOAD=${BUILD}/libcugraph.so
                timeout ${CAP} ./MOLT_LOOKUP_BENCH ${graph_args} \
                  --pcts \"${p}\" --windows ${WINDOWS} \
                  --queries ${QUERIES} --lookup_mix ${mx} --lookup_draw ${dr} \
                  ${LANCE_FLAGS}" >> "${log}" 2>&1
            else
              bin="${b}_LOOKUP_BENCH"
              [ "${b}" = "GUNROCK" ] && bin="$(gunrock_bin)"
              docker exec -e CUDA_VISIBLE_DEVICES="${dev}" "${CONTAINER}" bash -lc "
                source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
                cd ${BUILD}
                timeout ${CAP} ./${bin} ${graph_args} \
                  --pcts \"${p}\" --windows ${WINDOWS} \
                  --queries ${QUERIES} --lookup_mix ${mx} --lookup_draw ${dr}" >> "${log}" 2>&1
            fi
            echo "# exit=$? lines=$(grep -c '^LOOKUP' "${log}")" >> "${log}"
            echo "${b} ${tag} p${p} ${mx}/${dr} done, $(grep -c '^LOOKUP' "${log}") LOOKUP lines"
          done
        done
      done
    done
  done
}

run_group 0 ${GROUP0} &
run_group 1 ${GROUP1} &
run_group 2 ${GROUP2} &
run_group 3 ${GROUP3} &
wait

python3 "${HERE}/collect.py"
