#!/usr/bin/env bash
#
# Total triangle count through an insertion pipeline.
#
# THIS IS ../PageRank/run_pagerank.sh WITH THE TRIANGLE COUNT IN PLACE OF
# PAGERANK. Same container, same edge list, same ladder of batch percentages,
# same windows, same one-process-per-percentage rule, same GPU pinning, same
# warm-up. If something here looks unexplained, it is explained in that script
# or in the scan README, and the only intended differences are what each cell
# runs and the two notes below.
#
#   ./run_triangle_count.sh                    # scales 24 and 25, default ladder
#   ./run_triangle_count.sh --scales 24
#   ./run_triangle_count.sh --pcts "0.1 1 10"
#   ./run_triangle_count.sh --windows 5
#   ./run_triangle_count.sh --only MOLT
#   ./run_triangle_count.sh --verify           # check every count against a host count
#   ./run_triangle_count.sh --graphs ../../../real-world-datasets
#   ./run_triangle_count.sh --graphs DIR --scales ""   # datasets only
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

# THE GRAPH MUST BE UNDIRECTED, AND IT IS NOT BY DEFAULT. This is the one flag
# the other studies do not pass and this one cannot omit.
#
# A triangle is a property of an undirected graph, and the reference in
# tc_verify.h symmetrises its input before counting. The loader does not:
# --symmetrize defaults off, so without it the structure holds whichever
# directions the generator happened to emit while the reference counts the
# undirected graph, and the two are answering different questions. The failure
# is not loud. The count comes back a clean factor of six low -- each triangle
# found once from its single stored orientation instead of once per directed
# edge -- which looks exactly like a divisor mistake and was briefly mistaken
# for one. Both baselines need it: molt_tc_bench.cu states that its base "is
# symmetrised by the loader" and each window is handed over in both directions.
SYMMETRIZE="--symmetrize"
ONLY=""
VERIFY=""
CAP=3600
GRAPH_DIR=""

# TWO BASELINES, NOT SIX, AND THAT IS THE FINDING RATHER THAN A GAP. Only
# LANCE and cuStinger have a triangle count that can be driven over a graph
# this project grows by insertion. The other four each fail for their own
# reason -- a counter that is commented out, a count that is thrown away
# before it is returned, an entry point that is never instantiated, an
# algorithm wired to a static CSR -- and the README works through all of them
# one at a time, with the file and line for each. Nothing here was skipped for
# effort.
BASELINES="CUSTINGER MOLT"

# One group per device and never two processes on one device at once. The
# device numbers are inherited from the PageRank script so that the two studies
# can run at the same time without colliding; with only two baselines here the
# other four slots simply go unused.
declare -A GPU=( [CUSTINGER]=1 [MOLT]=4 )

# LANCE runs with the flags every other LANCE measurement in this project uses.
LANCE_FLAGS="--inline_low_degree 1 --partition 1 --iceberg 1 --sector 1 --rmm_pool"

# THE COUNT'S OWN PARAMETER IS NOT SHARED, for the same reason PageRank's stop
# constant is not: it does not mean the same thing to both baselines.
#
# Both decompose an intersection across several threads, and both are sensitive
# to how. LANCE selects a LOOKUP MODE -- one warp per query, one thread per
# query, or four lanes per level -- and `all` runs each and emits a row per
# mode, because which wins depends on the degree distribution. cuStinger splits
# each intersection across a fixed number of threads and takes that count plus
# a block size as arguments; cuStingerAlg's own test sweeps a grid of them. The
# defaults below are that grid's largest corner, which is also the single-run
# configuration its authors left uncommented.
#
# So each baseline gets the knob its own authors exposed, both are recorded in
# the log header, and neither is presented as the other's equivalent.
MOLT_TC_FLAGS="--tc_lookup all"
CUS_BLOCKDIM=256
CUS_TPI=32
CUS_TC_FLAGS="--tc_cus_blockdim ${CUS_BLOCKDIM} --tc_cus_tpi ${CUS_TPI}"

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
    timeout 300 ./${WARM_BIN} --rmat_scale 20 --rmat_edge_factor 16 ${SYMMETRIZE} \
      --pcts 0.1 --windows 2" > /dev/null 2>&1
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
# before any dataset runs.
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

# WHICH BASELINES EXIST IS READ OFF THE SOURCE TREE, not assumed, so that a
# baseline someone later writes a counter for joins the study by adding one
# file and nothing else.
TARGETS=""
HAVE=""
for b in ${BASELINES}; do
  lower="$(echo "${b}" | tr 'A-Z' 'a-z')"
  [ -f "${SRC}/${lower}_tc_bench.cu" ] || continue
  HAVE="${HAVE} ${b}"
  TARGETS="${TARGETS} ${b}_TC_BENCH"
done

if [ -z "${HAVE}" ]; then
  echo "no *_tc_bench.cu in ${SRC}" >&2
  exit 1
fi
echo "baselines with a bench:${HAVE}"

WARM_BIN="$(echo "${TARGETS}" | tr ' ' '\n' | grep -v '^$' | head -1)"

# The binaries. Built here rather than assumed, for the same reason the other
# studies build: a stale binary is indistinguishable from a result.
docker exec -e CUDA_VISIBLE_DEVICES=0 "${CONTAINER}" bash -lc "
  source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
  cd ${BUILD}
  cmake .. -GNinja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=ON > /dev/null
  ninja -j32 ${TARGETS}" || exit 1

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
        echo "# symmetrize=${SYMMETRIZE}"
        echo "# tc_params=per-baseline molt=\"${MOLT_TC_FLAGS}\" custinger=\"${CUS_TC_FLAGS}\""
      } > "${log}"
      if [ "${b}" = "MOLT" ]; then
        echo "# binary=MOLT_TC_BENCH" >> "${log}"
        docker exec -e CUDA_VISIBLE_DEVICES="${dev}" "${CONTAINER}" bash -lc "
          source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
          cd ${BUILD}
          export LD_PRELOAD=${BUILD}/libcugraph.so
          timeout ${CAP} ./MOLT_TC_BENCH ${graph_args} ${SYMMETRIZE} \
            --pcts \"${p}\" --windows ${WINDOWS} ${MOLT_TC_FLAGS} ${LANCE_FLAGS} ${VERIFY}" \
          >> "${log}" 2>&1
      else
        echo "# binary=${b}_TC_BENCH" >> "${log}"
        docker exec -e CUDA_VISIBLE_DEVICES="${dev}" "${CONTAINER}" bash -lc "
          source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
          cd ${BUILD}
          timeout ${CAP} ./${b}_TC_BENCH ${graph_args} ${SYMMETRIZE} \
            --pcts \"${p}\" --windows ${WINDOWS} ${CUS_TC_FLAGS} ${VERIFY}" \
          >> "${log}" 2>&1
      fi
      echo "# exit=$? lines=$(grep -c '^TRIANGLE' "${log}")" >> "${log}"
      echo "${b} ${tag} p${p} done, $(grep -c '^TRIANGLE' "${log}") TRIANGLE lines"
    done
  done
}

for b in ${HAVE}; do
  run_one "${b}" &
done
wait

python3 "${HERE}/collect.py"
