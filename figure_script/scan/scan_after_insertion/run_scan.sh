#!/usr/bin/env bash
#
# Neighborhood scan through an insertion pipeline.
#
# Companion to ../../Insertion/insertion_memory_and_runtime, which measures the
# insertion itself. Same container, same edge list, same baselines, same flags;
# what differs is that this study never rebuilds. One structure is built and
# then grown through the whole ladder of batch percentages, each cut into
# windows, and the entire graph is scanned after every window. A measurement at
# 10% therefore sits on a structure that already absorbed 0.1% and 1%.
#
# ONE PROCESS PER PERCENTAGE, matching the insertion study: the structure is
# built fresh for each percentage and then grown through that percentage's
# windows. Making the percentages cumulative on one structure instead put a hub
# through fifty consecutive spills and LANCE hit molt_max_levels = 11 during the
# 40% stage, which measures the ladder rather than the scan.
#
#   ./run_scan.sh                       # scales 24 and 25, the default ladder
#   ./run_scan.sh --scales 24
#   ./run_scan.sh --pcts "0.1 1 10"
#   ./run_scan.sh --windows 5
#   ./run_scan.sh --only MOLT
#   ./run_scan.sh --verify              # also check the scan against the input
#   ./run_scan.sh --graphs ../../../../real-world-datasets
#   ./run_scan.sh --graphs DIR --scales ""   # real-world only, no R-MAT
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOGS="${HERE}/logs"
BUILD=/raid/jnke/time-series/dynamic_graphs/IPDPS/dynamic_datastructure_baselines/LANCE/cpp/build
CONTAINER=lucid_burnell
CONDA_ENV=ppopp-dynamic-graph

SCALES="24 25"
PCTS="0.1 1 10 40 80"
WINDOWS=10
EDGE_FACTOR=16
ONLY=""
VERIFY=""
CAP=3600
# Real-world graphs, off unless --graphs points at a directory. Every file in
# it is swept, the loader detecting Matrix Market, SNAP edge lists and gzip
# from the content rather than the extension.
GRAPH_DIR=""

# LANCE runs with the flags every other LANCE measurement in this project uses;
# create_molt_graph_from_edgelist defaults three of them off, so stating them
# here is what keeps the structure the same one the rest of the paper measures.
# scan_work 0: enumerate from the binned form rather than rebuilding the flat
# bucket work list, which measured 46 ms against a 4 ms scan at scale 24 and
# changed neither the output nor the scan time. Set it to 1 for the ablation.
LANCE_FLAGS="--inline_low_degree 1 --partition 1 --iceberg 1 --sector 1 --rmm_pool --scan_work 0"

# GPU assignment, so the groups run side by side rather than in series. One
# group per device and never two processes on one device at once, because a
# baseline that shares a GPU competes for bandwidth with the one it is being
# compared against.
declare -A GPU=( [GPMA]=0 [LPMA]=0 [CUSTINGER]=1 [GUNROCK]=2 [FAIMGRAPH]=3 [MOLT]=4 [HORNET]=5 )
GROUP0="GPMA LPMA"
GROUP1="CUSTINGER"
GROUP2="GUNROCK"
GROUP3="FAIMGRAPH"
GROUP4="MOLT"
GROUP5="HORNET"

# A COLD DEVICE MEASURES ITS OWN CLOCK RAMP. Every percentage is its own
# process, so without this the first window of each one pays CUDA context
# creation and a GPU still at idle clocks; the old logs show it as Hornet's
# first index at 8.0 ms against 0.9 ms for every window after. This is a small
# throwaway run on the target device, not part of any measurement.
warm_gpu() {
  local dev="$1"
  docker exec -e CUDA_VISIBLE_DEVICES="${dev}" "${CONTAINER}" bash -lc "
    source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
    cd ${BUILD}
    export LD_PRELOAD=${BUILD}/libcugraph.so
    timeout 300 ./MOLT_SCAN_BENCH --rmat_scale 20 --rmat_edge_factor 16 \
      --pcts 0.1 --windows 2 ${LANCE_FLAGS}" > /dev/null 2>&1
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

# THE REAL-WORLD BATCH IS GENERATED, NOT CARVED OUT OF THE FILE, so the base
# is the whole dataset and a row labelled with a graph is measured on that
# graph. R-MAT gets its batch from a second generator stream, seed 1 against
# the base's seed 0; a file has no such stream, so graph_source draws both
# endpoints in proportion to degree, which reproduces the property that makes
# the R-MAT batch representative, that a vertex gains new edges in proportion
# to the edges it already holds. Nothing has to be passed for it: the
# benchmark picks the draw from whether --file was given. See graph_source.h.

# One token per graph, consumed by run_group. R-MAT first so the synthetic
# ladder is on the record before any dataset runs, and so an early abort still
# leaves the comparable rows.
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

# The binaries. Built here rather than assumed, for the same reason the other
# two studies build: a stale binary is indistinguishable from a result.
docker exec -e CUDA_VISIBLE_DEVICES=0 "${CONTAINER}" bash -lc "
  source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
  cd ${BUILD}
  cmake .. -GNinja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=ON > /dev/null
  ninja -j32 MOLT_SCAN_BENCH HORNET_SCAN_BENCH CUSTINGER_SCAN_BENCH \
             FAIMGRAPH_SCAN_BENCH GUNROCK_SCAN_BENCH GUNROCK_BIGPOOL_SCAN_BENCH \
             GPMA_SCAN_BENCH LPMA_SCAN_BENCH" || exit 1

# GUNROCK ALWAYS RUNS ON THE LARGER SLAB POOL, at every scale, so all of its
# rows come from one build. SlabHash sizes one eager pool for every overflow
# slab in the graph from slab_alloc_par::log_num_mem_blocks, fixed at compile
# time, so it cannot be a runtime flag; and when a batch needs more than the
# pool holds, the device-side allocator spins in warp_allocate with no
# exhaustion exit, so the cell stops rather than slowing down. The shipped
# 1.00 GiB pool stalls from scale 25, 10% upward in this study and in the
# insertion study alike. GUNROCK_BIGPOOL_SCAN_BENCH is the same source at
# 8 GiB, which carries every cell up to scale 26, 80%. See the CMake note for
# the measurements behind the size.
GUNROCK_BIN=GUNROCK_BIGPOOL_SCAN_BENCH

run_group() {
  local dev="$1"; shift
  local baselines="$*"
  # Only if this group has something to run, so --only does not warm six idle
  # devices.
  for b in ${baselines}; do
    if [ -z "${ONLY}" ] || [ "${ONLY}" = "${b}" ]; then warm_gpu "${dev}"; break; fi
  done
  for t in ${TARGETS}; do
    # One token, two shapes. R-MAT takes a scale and an edge factor; a file
    # takes a path and the hold-out that supplies its batch. The tag is what
    # names the log, and collect.py keys on the graph= field the benchmark
    # prints rather than on this, so a tag is for humans reading logs/.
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

    for b in ${baselines}; do
      [ -n "${ONLY}" ] && [ "${ONLY}" != "${b}" ] && continue
      for p in ${PCTS}; do
      local log="${LOGS}/${b}_${tag}_p${p}_${STAMP}.log"
      {
        echo "# $(date -Is) baseline=${b} graph=${tag} pct=${p} windows=${WINDOWS} device=${dev}"
      } > "${log}"
      if [ "${b}" = "MOLT" ]; then
        docker exec -e CUDA_VISIBLE_DEVICES="${dev}" "${CONTAINER}" bash -lc "
          source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
          cd ${BUILD}
          export LD_PRELOAD=${BUILD}/libcugraph.so
          timeout ${CAP} ./MOLT_SCAN_BENCH ${graph_args} \
            --pcts \"${p}\" --windows ${WINDOWS} ${LANCE_FLAGS} ${VERIFY}" >> "${log}" 2>&1
      else
        local bin="${b}_SCAN_BENCH"
        [ "${b}" = "GUNROCK" ] && bin="${GUNROCK_BIN}"
        echo "# binary=${bin}" >> "${log}"
        docker exec -e CUDA_VISIBLE_DEVICES="${dev}" "${CONTAINER}" bash -lc "
          source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
          cd ${BUILD}
          timeout ${CAP} ./${bin} ${graph_args} \
            --pcts \"${p}\" --windows ${WINDOWS} ${VERIFY}" >> "${log}" 2>&1
      fi
      echo "# exit=$? lines=$(grep -c '^SCAN' "${log}")" >> "${log}"
      echo "${b} ${tag} p${p} done, $(grep -c '^SCAN' "${log}") SCAN lines"
      done
    done
  done
}

run_group 0 ${GROUP0} &
run_group 1 ${GROUP1} &
run_group 2 ${GROUP2} &
run_group 3 ${GROUP3} &
run_group 4 ${GROUP4} &
run_group 5 ${GROUP5} &
wait

python3 "${HERE}/collect.py"
