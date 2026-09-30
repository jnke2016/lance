#!/usr/bin/env bash
#
# PageRank through an insertion pipeline.
#
# THIS IS ../scan/scan_after_insertion/run_scan.sh WITH PAGERANK IN PLACE OF
# THE SCAN. Same container, same edge list, same ladder of batch percentages,
# same windows, same one-process-per-percentage rule, same GPU pinning. If
# something here looks unexplained, it is explained in that script or in the
# scan README, and the only intended difference is what each cell runs.
#
#   ./run_pagerank.sh                     # scales 24 and 25, the default ladder
#   ./run_pagerank.sh --scales 24
#   ./run_pagerank.sh --pcts "0.1 1 10"
#   ./run_pagerank.sh --windows 5
#   ./run_pagerank.sh --only MOLT
#   ./run_pagerank.sh --verify            # also check the ranks against a reference
#   ./run_pagerank.sh --graphs ../../../real-world-datasets
#   ./run_pagerank.sh --graphs DIR --scales ""   # datasets only
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOGS="${HERE}/logs"
ROOT=/raid/jnke/time-series/dynamic_graphs/IPDPS/dynamic_datastructure_baselines/LANCE/cpp
BUILD="${ROOT}/build"
SRC="${ROOT}/tests/benchmarks"
CONTAINER=lucid_burnell
CONDA_ENV=ppopp-dynamic-graph

SCALES="24 25"
PCTS="0.1 1 10 40 80"
WINDOWS=10
EDGE_FACTOR=16
ONLY=""
VERIFY=""
CAP=3600

# Real-world graphs, off unless --graphs points at a directory. The base is the
# whole file and the batch is generated from its degree distribution, which
# needs no flag; the benchmark selects the draw from --file.
#
# READ REAL-WORLD PAGERANK WITH MORE CARE THAN THE COST STUDIES. A generated
# batch reproduces the base's degree distribution but not its locality or its
# clustering, and PageRank is one of the two studies here whose OUTPUT depends
# on topology rather than only its cost: adding degree-weighted random edges to
# a road network moves the ranks for a reason that belongs to the generator
# rather than to the dataset. The runtime and iteration counts are comparable
# across baselines on the same grown graph, which is what this study reports;
# the ranks themselves are not a statement about the dataset. See
# graph_source.h.
GRAPH_DIR=""

# EVERY BASELINE RUNS THE PAGERANK ITS OWN AUTHORS WROTE, so only two of the
# three parameters can be pinned, and the third must not be.
#
# The damping factor and the iteration ceiling mean the same thing everywhere,
# so both are pinned here. The stop CONSTANT does not: these six stop on an L1
# change over the whole vector, on a count of vertices that moved by more than
# a fraction of their old rank, on the L2 distance between two normalised
# vectors, and in one case on nothing at all. There is no value that means the
# same thing to all of them, so no --pr_threshold is passed and each binary
# uses the constant its own authors chose. Every one is printed in the log
# header below and listed in the README.
#
# This is also why pr_ms cannot be read across baselines. See the README and
# pagerank_report.h; the collector prints the recurrence beside every row.
PR_DELTA=0.85
PR_MAX_ITER=50
PR_FLAGS="--pr_delta ${PR_DELTA} --pr_max_iter ${PR_MAX_ITER}"

# LANCE runs with the flags every other LANCE measurement in this project uses;
# create_molt_graph_from_edgelist defaults three of them off, so stating them
# here is what keeps the structure the same one the rest of the paper measures.
LANCE_FLAGS="--inline_low_degree 1 --partition 1 --iceberg 1 --sector 1 --rmm_pool"

# SIX BASELINES, NOT SEVEN. LPMA is absent by design, not by omission: its only
# PageRank is a vendored copy of nvgraph's over a host CSR, and RPMA keeps no
# row offsets to retarget it onto. See the README.
BASELINES="GPMA CUSTINGER GUNROCK FAIMGRAPH MOLT HORNET"

# One group per device and never two processes on one device at once, because a
# baseline that shares a GPU competes for bandwidth with the one it is being
# compared against.
declare -A GPU=( [GPMA]=0 [CUSTINGER]=1 [GUNROCK]=2 [FAIMGRAPH]=3 [MOLT]=4 [HORNET]=5 )

# A COLD DEVICE MEASURES ITS OWN CLOCK RAMP. Every percentage is its own
# process, so without this the first window of each one pays CUDA context
# creation and a GPU still at idle clocks. A small throwaway run on the target
# device, not part of any measurement.
warm_gpu() {
  local dev="$1"
  docker exec -e CUDA_VISIBLE_DEVICES="${dev}" "${CONTAINER}" bash -lc "
    source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
    cd ${BUILD}
    export LD_PRELOAD=${BUILD}/libcugraph.so
    timeout 300 ./${WARM_BIN} --rmat_scale 20 --rmat_edge_factor 16 \
      --pcts 0.1 --windows 2 ${PR_FLAGS}" > /dev/null 2>&1
}

while [ $# -gt 0 ]; do
  case "$1" in
    --scales)  SCALES="$2"; shift 2 ;;
    --pcts)    PCTS="$2"; shift 2 ;;
    --windows) WINDOWS="$2"; shift 2 ;;
    --only)    ONLY="$2"; shift 2 ;;
    --verify)  VERIFY="--verify"; shift ;;
    --cap)     CAP="$2"; shift 2 ;;
    --graphs)  GRAPH_DIR="$2"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "${LOGS}"
STAMP="$(date +%Y%m%d_%H%M%S)"

# One token per graph, R-MAT first so the synthetic ladder is on the record
# before any dataset runs. Named GRAPHS and not TARGETS: TARGETS below is the
# ninja target list.
GRAPHS=""
for s in ${SCALES}; do GRAPHS="${GRAPHS} rmat:${s}"; done
if [ -n "${GRAPH_DIR}" ]; then
  for f in "${GRAPH_DIR}"/*; do
    [ -f "${f}" ] || continue
    GRAPHS="${GRAPHS} file:${f}"
  done
fi
if [ -z "${GRAPHS// /}" ]; then
  echo "nothing to run: --scales is empty and --graphs gave no files" >&2
  exit 2
fi

# WHICH BASELINES EXIST IS READ OFF THE SOURCE TREE, not assumed. The study is
# being filled in one baseline at a time, and a target that has no source is a
# ninja failure rather than a skipped cell, so the target list is derived.
TARGETS=""
HAVE=""
for b in ${BASELINES}; do
  lower="$(echo "${b}" | tr 'A-Z' 'a-z')"
  [ -f "${SRC}/${lower}_pagerank_bench.cu" ] || continue
  HAVE="${HAVE} ${b}"
  TARGETS="${TARGETS} ${b}_PAGERANK_BENCH"
  # Gunrock always runs on the larger slab pool; see the note below.
  [ "${b}" = "GUNROCK" ] && TARGETS="${TARGETS} GUNROCK_BIGPOOL_PAGERANK_BENCH"
done

if [ -z "${HAVE}" ]; then
  echo "no *_pagerank_bench.cu in ${SRC}" >&2
  exit 1
fi
echo "baselines with a bench:${HAVE}"

# The device warm-up needs some binary that drives the same pipeline; use the
# first one that exists rather than hard-coding LANCE's, which may not be
# written yet.
WARM_BIN="$(echo "${TARGETS}" | tr ' ' '\n' | grep -v '^$' | head -1)"

# The binaries. Built here rather than assumed, for the same reason the other
# studies build: a stale binary is indistinguishable from a result.
docker exec -e CUDA_VISIBLE_DEVICES=0 "${CONTAINER}" bash -lc "
  source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
  cd ${BUILD}
  cmake .. -GNinja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=ON > /dev/null
  ninja -j32 ${TARGETS}" || exit 1

# GUNROCK ALWAYS RUNS ON THE LARGER SLAB POOL, at every scale, so all of its
# rows come from one build. SlabHash sizes one eager pool for every overflow
# slab from a compile-time constant, so it cannot be a runtime flag; and when a
# batch needs more than the pool holds, the device-side allocator spins in
# warp_allocate with no exhaustion exit, so the cell stops rather than slowing
# down. The shipped 1.00 GiB pool stalls from scale 25, 10% upward in every
# study here. The BIGPOOL binary is the same source at 8 GiB. See the CMake
# note for the measurements behind the size.
GUNROCK_BIN=GUNROCK_BIGPOOL_PAGERANK_BENCH

run_one() {
  local b="$1"
  local dev="${GPU[$b]}"
  [ -n "${ONLY}" ] && [ "${ONLY}" != "${b}" ] && return 0
  warm_gpu "${dev}"
  for t in ${GRAPHS}; do
    # One token, two shapes: R-MAT takes a scale and an edge factor, a file
    # takes a path. The tag names the log; the collector keys on the graph=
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
      local log="${LOGS}/${b}_${tag}_p${p}_${STAMP}.log"
      {
        echo "# $(date -Is) baseline=${b} graph=${tag} pct=${p} windows=${WINDOWS} device=${dev}"
        echo "# pr_delta=${PR_DELTA} pr_max_iter=${PR_MAX_ITER} pr_threshold=per-baseline"
      } > "${log}"
      if [ "${b}" = "MOLT" ]; then
        echo "# binary=MOLT_PAGERANK_BENCH" >> "${log}"
        docker exec -e CUDA_VISIBLE_DEVICES="${dev}" "${CONTAINER}" bash -lc "
          source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
          cd ${BUILD}
          export LD_PRELOAD=${BUILD}/libcugraph.so
          timeout ${CAP} ./MOLT_PAGERANK_BENCH ${graph_args} \
            --pcts \"${p}\" --windows ${WINDOWS} ${PR_FLAGS} ${LANCE_FLAGS} ${VERIFY}" >> "${log}" 2>&1
      else
        local bin="${b}_PAGERANK_BENCH"
        [ "${b}" = "GUNROCK" ] && bin="${GUNROCK_BIN}"
        echo "# binary=${bin}" >> "${log}"
        docker exec -e CUDA_VISIBLE_DEVICES="${dev}" "${CONTAINER}" bash -lc "
          source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
          cd ${BUILD}
          timeout ${CAP} ./${bin} ${graph_args} \
            --pcts \"${p}\" --windows ${WINDOWS} ${PR_FLAGS} ${VERIFY}" >> "${log}" 2>&1
      fi
      echo "# exit=$? lines=$(grep -c '^PAGERANK' "${log}")" >> "${log}"
      echo "${b} ${tag} p${p} done, $(grep -c '^PAGERANK' "${log}") PAGERANK lines"
    done
  done
}

for b in ${HAVE}; do
  run_one "${b}" &
done
wait

python3 "${HERE}/collect.py"
