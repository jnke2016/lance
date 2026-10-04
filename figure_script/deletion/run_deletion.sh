#!/usr/bin/env bash
#
# Deletion through an insertion pipeline.
#
# Companion to ../lookup/lookup_after_insertion, which measures point lookup
# on the same pipeline. Same container, same edge list, same baselines, same
# window plan, same build; what differs is that each window also removes a
# set of edges, timed on its own clock. A deletion asks the structure to
# find an edge and then unmake it, and the seven systems answer in the same
# three ways they answer a lookup, so the mechanism travels with every row:
# a bounded probe for LANCE and Gunrock, a descent plus a segment scan for
# the two PMAs, and a linear walk of a neighbour list for Hornet, cuSTINGER
# and faimGraph.
#
# THE TWO CLOCKS ARE THE POINT. Every published number for these systems
# folds deletion into an "update": the PMA paper reports one figure per slide
# of its sliding window and the 2025 survey reports one throughput per batch,
# and both are the sum of an insert and a delete. Each row here carries
# insert_ms and delete_ms separately and a derived update_ms beside them, so
# the isolated cost and the fused one come from the same run.
#
# THREE AXES, AND NONE OF THEM IS A TUNING KNOB:
#
#   --froms  base | batch | mixed
#       Which population is removed. A base edge sits where the BUILD put it
#       and a batch edge where an INSERT put it, which are different places
#       in all seven structures. On a real-world file only the base draw
#       removes edges the dataset actually has, because the insertion batch
#       is synthesised from the degree distribution.
#
#   --mixes  hits | misses | mixed
#       Whether the set is present, screened absent from the base and the
#       whole batch, or 50/50. Without the miss column a deletion rate is
#       partly a measure of how often the draw happened to hit.
#
#   --lags   N
#       Window w removes what window w-N was planned to remove. 0 deletes
#       what was just inserted, which is the best case for a hash and the
#       worst for an adjacency list and lets the graph never grow; 1 is the
#       sliding window and leaves the last window a pure drain.
#
#   ./run_deletion.sh                      # scales 24 and 25, the full grid
#   ./run_deletion.sh --scales 24
#   ./run_deletion.sh --pcts "0.1 1 10"
#   ./run_deletion.sh --froms batch --mixes hits --lags 1
#   ./run_deletion.sh --order bursty          # correlated arrival order
#   ./run_deletion.sh --hot 1.0               # hot and quiet windows
#   ./run_deletion.sh --only MOLT
#   ./run_deletion.sh --graphs ../../../real-world-datasets
#   ./run_deletion.sh --graphs DIR --scales ""   # datasets only
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOGS="${HERE}/logs"
# Two levels up from figure_script/<experiment> is the repository root.
BUILD="$(cd "${HERE}/../.." && pwd)/dynamic_datastructure_baselines/LANCE/cpp/build"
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
FROMS="batch base"
MIXES="hits misses mixed"
LAGS="1"
WINDOWS=10
EDGE_FACTOR=16
STREAM_HOT=0
# WHICH edges share a window, as opposed to how many of them there are.
# uniform is a shuffle, so consecutive edges touch unrelated vertices.
# bursty wakes a VERTEX at a random time and lets it bring its edges, so a
# hub delivers its whole neighbourhood at once. Independent of --hot. Every
# row carries edges_per_src and top_src_share so the burst can be verified
# rather than assumed. See graph_source.h.
STREAM_ORDER=uniform
ONLY=""
# NOTE 2026-10-02: CAP is now a 1 hr TOTAL wall-clock budget PER BASELINE
# (ORIGINAL was a per-cell timeout). See run_group for the deadline logic.
CAP=3600
# Real-world graphs, off unless --graphs points at a directory. The base is
# the whole file and the insertion batch is generated from its degree
# distribution; no extra flag is needed, the benchmark selects the draw from
# --file. See graph_source.h.
GRAPH_DIR=""

# LANCE runs with the flags every other LANCE measurement in this project
# uses. There is one row per window rather than three, unlike the lookup:
# molt_lookup_mode_t is three trades and all three are worth measuring, but
# the delete has one kernel per path and no such choice.
LANCE_FLAGS="--inline_low_degree 1 --partition 1 --iceberg 1 --sector 1 --rmm_pool"

# Four devices, two baselines each except Gunrock, which runs alone because
# its slab pool is allocated eagerly at 8 GiB and would crowd a neighbour.
# Within a group the baselines run one after the other, never together, so a
# row is never measured on a device that is serving someone else. Same map as
# the lookup study, so the two sets of insert_ms columns are comparable.
declare -A GPU=( [MOLT]=0 [HORNET]=0 [GPMA]=1 [LPMA]=1 [CUSTINGER]=2 [FAIMGRAPH]=2 [GUNROCK]=3 )
GROUP0="MOLT HORNET"
GROUP1="GPMA LPMA"
GROUP2="CUSTINGER FAIMGRAPH"
GROUP3="GUNROCK"

while [ $# -gt 0 ]; do
  case "$1" in
    --scales)  SCALES="$2"; shift 2 ;;
    --pcts)    PCTS="$2"; shift 2 ;;
    --froms)   FROMS="$2"; shift 2 ;;
    --mixes)   MIXES="$2"; shift 2 ;;
    --lags)    LAGS="$2"; shift 2 ;;
    --windows) WINDOWS="$2"; shift 2 ;;
    --hot)     STREAM_HOT="$2"; shift 2 ;;
    --order)   STREAM_ORDER="$2"; shift 2 ;;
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
    # NOTE 2026-10-03: it-* left out for now; it will be run later.
    case "$(basename "${f}")" in it-*) continue ;; esac
    TARGETS="${TARGETS} file:${f}"
  done
fi
if [ -z "${TARGETS// /}" ]; then
  echo "nothing to run: --scales is empty and --graphs gave no files" >&2
  exit 2
fi

# NOTE 2026-10-02: the build step removed, as in every other runner. A runner
# measures what is on disk; it does not decide when to compile. Build the tree
# yourself with ./build.sh libcugraph, once, and run the sweeps against it.
# ORIGINAL:
#   docker exec -e CUDA_VISIBLE_DEVICES=0 "${CONTAINER}" bash -lc "
#     source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
#     cd ${BUILD}
#     cmake .. -GNinja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=ON > /dev/null
#     ninja -j32 MOLT_DELETION_BENCH HORNET_DELETION_BENCH CUSTINGER_DELETION_BENCH \
#                FAIMGRAPH_DELETION_BENCH GUNROCK_BIGPOOL_DELETION_BENCH \
#                GPMA_DELETION_BENCH LPMA_DELETION_BENCH" || exit 1

# Gunrock's slab pool is a compile-time template argument, so its size cannot
# be a flag. It runs on GUNROCK_BIGPOOL_DELETION_BENCH, built with
# SLABHASH_LOG_NUM_MEM_BLOCKS=11 for an 8 GiB pool, at every scale rather
# than only the large ones, so all of its rows come from one build. Same
# choice and same size as the lookup and scan studies.
gunrock_bin() { echo "GUNROCK_BIGPOOL_DELETION_BENCH"; }

# A COLD GPU IS A SLOW GPU. The first kernel of a process pays for the clocks
# ramping from idle, and at these batch sizes a deletion is a few
# milliseconds, so a cold start is a large fraction of the measurement. The
# per-window structure cannot absorb it, because the ramp is per device and
# not per structure. So one short real workload is run on the device first,
# at a scale small enough to cost seconds, and its output is discarded.
warm_up() {
  local dev="$1"
  docker exec -e CUDA_VISIBLE_DEVICES="${dev}" "${CONTAINER}" bash -lc "
    source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
    cd ${BUILD}
    export LD_PRELOAD=${BUILD}/libcugraph.so
    timeout 300 ./MOLT_DELETION_BENCH --rmat_scale 20 --rmat_edge_factor 16 \
      --pcts 1 --windows 2 ${LANCE_FLAGS}" > /dev/null 2>&1
}

run_group() {
  local dev="$1"; shift
  local baselines="$*"
  for b in ${baselines}; do
    # --only takes a list, so a subset can be run without disturbing the GPU
    # map: two baselines that share a device still run one after the other.
    if [ -n "${ONLY}" ]; then
      case " ${ONLY} " in *" ${b} "*) ;; *) continue ;; esac
    fi

    # Per baseline, not per group: a baseline that follows a long-running one
    # starts on a device whose clocks have already dropped back.
    warm_up "${dev}"

    # NOTE 2026-10-02: one 1 hr wall-clock budget per baseline (CAP). Each cell
    # runs under `timeout <remaining>`; once the hour is gone the baseline's
    # remaining cells are skipped rather than started.
    local __deadline=$(( $(date +%s) + CAP ))

    for t in ${TARGETS}; do
      # One token, two shapes: R-MAT takes a scale and an edge factor, a file
      # takes a path. The tag names the log; a reader keys on the graph=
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
        for fr in ${FROMS}; do
          for mx in ${MIXES}; do
            for lg in ${LAGS}; do
              local __rem=$(( __deadline - $(date +%s) ))
              if [ ${__rem} -le 0 ]; then
                echo "${b} ${tag} p${p} ${fr}/${mx}/lag${lg} SKIPPED (1h total budget spent)"
                continue
              fi
              local log="${LOGS}/${b}_${tag}_p${p}_${fr}_${mx}_lag${lg}_${STREAM_ORDER}_${STAMP}.log"
              {
                echo "# $(date -Is) baseline=${b} graph=${tag} pct=${p} from=${fr}" \
                     "mix=${mx} lag=${lg} windows=${WINDOWS} hot=${STREAM_HOT}" \
                     "order=${STREAM_ORDER} device=${dev}"
              } > "${log}"
              local common="${graph_args} --pcts \"${p}\" --windows ${WINDOWS} \
                --stream_hot ${STREAM_HOT} --stream_order ${STREAM_ORDER} --delete_from ${fr} --delete_mix ${mx} \
                --delete_lag ${lg}"
              if [ "${b}" = "MOLT" ]; then
                docker exec -e CUDA_VISIBLE_DEVICES="${dev}" "${CONTAINER}" bash -lc "
                  source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
                  cd ${BUILD}
                  export LD_PRELOAD=${BUILD}/libcugraph.so
                  timeout ${__rem} ./MOLT_DELETION_BENCH ${common} ${LANCE_FLAGS}" \
                  >> "${log}" 2>&1
              else
                bin="${b}_DELETION_BENCH"
                [ "${b}" = "GUNROCK" ] && bin="$(gunrock_bin)"
                docker exec -e CUDA_VISIBLE_DEVICES="${dev}" "${CONTAINER}" bash -lc "
                  source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
                  cd ${BUILD}
                  timeout ${__rem} ./${bin} ${common}" >> "${log}" 2>&1
              fi
              echo "# exit=$? lines=$(grep -c '^DELETION' "${log}")" >> "${log}"
              echo "${b} ${tag} p${p} ${fr}/${mx}/lag${lg} done," \
                   "$(grep -c '^DELETION' "${log}") DELETION lines"
            done
          done
        done
      done
    done
  done
}

# NOTE 2026-10-02: --only spreads instead of serialising. The four groups
# above are unchanged and still the default. A sweep narrowed to a subset used
# to inherit the pairing, so `--only "MOLT HORNET"` ran them one after the
# other on device 0 while three devices sat idle. A named subset now gets a
# device each, which keeps the only property that mattered: no two baselines
# on a device at once. ORIGINAL: the four lines below ran unconditionally.
if [ -n "${ONLY}" ]; then
  _d=0
  for _b in ${ONLY}; do
    if [ -z "${GPU[${_b}]+x}" ]; then
      echo "unknown baseline in --only: ${_b}" >&2
      exit 2
    fi
    run_group "${_d}" "${_b}" &
    _d=$((_d + 1))
  done
else
run_group 0 ${GROUP0} &
run_group 1 ${GROUP1} &
run_group 2 ${GROUP2} &
run_group 3 ${GROUP3} &
fi
wait
