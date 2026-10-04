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
# NOTE 2026-10-02: the root is derived and the container is read from the
# environment, as in every other runner. A hard-coded absolute path and a
# machine-local container name are not something to commit. ORIGINAL:
#   ROOT=<absolute path to>/dynamic_datastructure_baselines/LANCE/cpp
#   CONTAINER=<the container name>
ROOT="$(cd "${HERE}/../.." && pwd)/dynamic_datastructure_baselines/LANCE/cpp"
BUILD="${ROOT}/build"
SRC="${ROOT}/tests/benchmarks"
# NOTE 2026-10-02: the container falls back to a default instead of refusing
# to start, so that the common case needs no exports. LANCE_CONTAINER still
# overrides it, as LANCE_CONDA_ENV overrides the env. ORIGINAL:
#   CONTAINER="${LANCE_CONTAINER:-}"
#   if [ -z "${CONTAINER}" ]; then
#     echo "set LANCE_CONTAINER to the name of your container, e.g." >&2
#     echo "  export LANCE_CONTAINER=my-container" >&2
#     exit 2
#   fi
CONTAINER="${LANCE_CONTAINER:-lucid_burnell}"
CONDA_ENV="${LANCE_CONDA_ENV:-ppopp-dynamic-graph}"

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
# NOTE 2026-10-02: CAP is now a 1 hr TOTAL wall-clock budget PER BASELINE
# (ORIGINAL was a per-cell timeout). See run_one for the deadline logic.
CAP=3600
GRAPH_DIR=""
# NOTE 2026-10-03: which files of --graphs to run, and a device that overrides
# the GPU map for every baseline of this invocation. Defaults unchanged.
GRAPH_GLOB="*"
DEVICE=""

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
# NOTE 2026-10-03: --deep_levels 1 added; every LANCE run uses it. ORIGINAL:
#   LANCE_FLAGS="--inline_low_degree 1 --partition 1 --iceberg 1 --sector 1 --rmm_pool"
LANCE_FLAGS="--inline_low_degree 1 --partition 1 --iceberg 1 --sector 1 --deep_levels 1 --rmm_pool"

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
    --graph_glob) GRAPH_GLOB="$2"; shift 2 ;;
    --device)  DEVICE="$2"; shift 2 ;;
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
  # NOTE 2026-10-03: the glob was fixed at *. ORIGINAL:
  #   for f in "${GRAPH_DIR}"/*; do
  for f in "${GRAPH_DIR}"/${GRAPH_GLOB}; do
    [ -f "${f}" ] || continue
    # NOTE 2026-10-03: it-* left out for now; it will be run later. Named
    # explicitly through --graph_glob, it runs.
    if [ "${GRAPH_GLOB}" = "*" ]; then
      case "$(basename "${f}")" in it-*) continue ;; esac
    fi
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

# NOTE 2026-10-02: the build step removed, as in every other runner. A runner
# measures what is on disk; it does not decide when to compile. Build the tree
# yourself with ./build.sh libcugraph, once, and run the sweeps against it.
# ORIGINAL:
#   docker exec -e CUDA_VISIBLE_DEVICES=0 "${CONTAINER}" bash -lc "
#     source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
#     cd ${BUILD}
#     cmake .. -GNinja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=ON > /dev/null
#     ninja -j32 ${TARGETS}" || exit 1

run_one() {
  local b="$1"
  # NOTE 2026-10-03: --device overrides the map. ORIGINAL:
  #   local dev="${GPU[$b]}"
  local dev="${DEVICE:-${GPU[$b]}}"
  # NOTE 2026-10-02: --only takes a list, as in every other runner, rather
  # than a single name. The old test compared the whole string to one
  # baseline, so `--only "MOLT CUSTINGER"` matched nothing and the sweep ran
  # nothing while reporting success.
  # ORIGINAL: [ -n "${ONLY}" ] && [ "${ONLY}" != "${b}" ] && return 0
  if [ -n "${ONLY}" ]; then
    local wanted=0
    for _o in ${ONLY}; do [ "${_o}" = "${b}" ] && wanted=1; done
    [ "${wanted}" = 1 ] || return 0
  fi
  warm_gpu "${dev}"
  # NOTE 2026-10-02: one 1 hr wall-clock budget per baseline (CAP). Each cell
  # runs under `timeout <remaining>`; once the hour is gone the baseline's
  # remaining cells are skipped rather than started.
  local __deadline=$(( $(date +%s) + CAP ))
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
      local __rem=$(( __deadline - $(date +%s) ))
      if [ ${__rem} -le 0 ]; then
        echo "${b} ${tag} p${p} SKIPPED (1h total budget spent)"
        continue
      fi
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
          timeout ${__rem} ./MOLT_TC_BENCH ${graph_args} ${SYMMETRIZE} \
            --pcts \"${p}\" --windows ${WINDOWS} ${MOLT_TC_FLAGS} ${LANCE_FLAGS} ${VERIFY}" \
          >> "${log}" 2>&1
      else
        echo "# binary=${b}_TC_BENCH" >> "${log}"
        docker exec -e CUDA_VISIBLE_DEVICES="${dev}" "${CONTAINER}" bash -lc "
          source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
          cd ${BUILD}
          timeout ${__rem} ./${b}_TC_BENCH ${graph_args} ${SYMMETRIZE} \
            --pcts \"${p}\" --windows ${WINDOWS} ${CUS_TC_FLAGS} ${VERIFY}" \
          >> "${log}" 2>&1
      fi
      echo "# exit=$? lines=$(grep -c '^TRIANGLE' "${log}")" >> "${log}"
      echo "${b} ${tag} p${p} done, $(grep -c '^TRIANGLE' "${log}") TRIANGLE lines"
    done
  done
}

# NOTE 2026-10-02: a name not in the GPU map is refused rather than silently
# skipped, so a typo in --only cannot look like an empty result.
for _b in ${ONLY}; do
  if [ -z "${GPU[${_b}]+x}" ]; then
    echo "unknown baseline in --only: ${_b}" >&2
    echo "this study has: ${!GPU[*]}" >&2
    exit 2
  fi
done

for b in ${HAVE}; do
  run_one "${b}" &
done
wait

# NOTE 2026-10-03: collect.py is not run from here. ORIGINAL:
#   python3 "${HERE}/collect.py"
