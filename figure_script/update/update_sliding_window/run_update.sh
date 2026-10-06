#!/usr/bin/env bash
#
# A sliding window over a graph stream: insertion and deletion fused.
#
# This is PVLDB 11(1):107-120's update experiment, run on all seven systems
# instead of four. Their words for what one update is: "Whenever the window
# slides, we need to update the graph by deleting expired edges and inserting
# arrived edges until there are no new edges left in the stream." So a slide
# removes a window's worth of the oldest live edges and admits a window's
# worth of arrivals, and the live edge count comes back to where it started.
# See README.md for the protocol and for which parts of it are theirs.
#
# WHAT THIS IS NOT. The deletion study next door grows the graph: it inserts
# a window and removes a set, with --lags, --froms and --mixes as its axes,
# and the live count drifts. Nothing drifts here. There is no lag, the removal
# is always present and always from the base, and the only axes are the
# arrival model, the slide size, and whether the two halves go in one call.
#
# THE SLIDE IS A PERCENTAGE, NOT A COUNT. Their Figure 7 sweeps a fixed edge
# count and Figures 8 to 10 use 0.01%, 0.1% and 1% of the dataset. A count
# would mean a different number of windows per scale and per file, so the
# percentage is what is swept here and --windows fixes how many slides a
# percentage is cut into. At --pcts 100 the base has drained completely and
# the live graph is the arrival stream alone, which is the largest slide this
# protocol admits: past it the expiry would wrap and remove an edge twice,
# and the benchmark refuses rather than reporting it.
#
# TWO AXES, AND NEITHER IS A TUNING KNOB:
#
#   --arrivals  I1 | I2
#       WHICH edges arrive and in what order, which is where this is an
#       expansion of theirs rather than a repeat. Their stream is "we
#       randomly set the timestamps of all edges", so every edge arrives and
#       the order is a shuffle: that is I1. I2 wakes a vertex and lets it
#       deliver its whole neighbourhood inside one window, with hot and quiet
#       periods alternating and the batch leaned on hubs. A structure that
#       reuses an expired slot and one that does not diverge under I2 and not
#       under I1, which is the point of having both.
#
#   --fuses  1 0
#       Whether the slide is one call or two. Only two of the seven can fuse:
#       for a PMA a deletion is an update whose value is the empty value, so
#       update_gpma and update_rpma take both halves in one array. The other
#       five have two entry points and no call that takes both, so they run
#       two passes whatever this says. With --fuses "1 0" the two PMAs report
#       both, and what the fusion is worth is a measurement rather than an
#       argument.
#
#   ./run_update.sh --figure 2             # Figure 2: --pcts 100 with slides
#                                          # of 5000/500/50, both arrivals
#   ./run_update.sh --figure 2 --arrivals I2
#   ./run_update.sh --figure 2 --windows 50
#   ./run_update.sh --figure 2 --scales 22 --edge_factor 32
#   ./run_update.sh --figure 2 --graphs <datasets dir>
#
#   ./run_update.sh                        # scales 24 and 25, the full grid
#   ./run_update.sh --scales 24
#   ./run_update.sh --pcts "1 10 100"
#   ./run_update.sh --arrivals I2
#   ./run_update.sh --fuses "1 0" --only "GPMA LPMA"
#   ./run_update.sh --only MOLT
#   ./run_update.sh --graphs ../../../real-world-datasets
#   ./run_update.sh --graphs DIR --scales ""   # datasets only
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOGS="${HERE}/logs"
# Three levels up from figure_script/update/<experiment> is the repository
# root. One deeper than the deletion study, which sits directly under
# figure_script.
BUILD="$(cd "${HERE}/../../.." && pwd)/dynamic_datastructure_baselines/LANCE/cpp/build"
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
# 100 is in the default sweep because it is the only point at which the base
# has gone entirely and the structure holds nothing it was built with, which
# is the case a design that never reclaims a slot cannot hide.
PCTS="1 10 40 80 100"
ARRIVALS="I1 I2"
FUSES="1"
# NOTE 2026-10-01: --windows is a swept LIST, not one value. The slide size is
# the axis GPMA sweeps, and at --pcts 100 the slide is 100%/windows, so the
# window count IS the slide size and a figure needs several of them in one
# invocation. ORIGINAL:
#   WINDOWS=10
WINDOWS="10"
EDGE_FACTOR=16
ONLY=""
# NOTE 2026-10-02: CAP is now a 1 hr TOTAL wall-clock budget PER BASELINE
# (ORIGINAL was a per-cell timeout). See run_group for the deadline logic.
CAP=3600
# Real-world graphs, off unless --graphs points at a directory. The base is
# the whole file and the arrival stream is generated from its degree
# distribution; no extra flag is needed, the benchmark selects the draw from
# --file. See graph_source.h.
GRAPH_DIR=""

# THE TWO ARRIVAL MODELS, and they are the same two the insertion and lookup
# studies use, so a slide here and an insertion there are the same stream.
# I1 is a shuffle with flat windows and an unweighted draw, which is what
# their "randomly set the timestamps" gives. I2 wakes a vertex, alternates
# hot and quiet periods, and leans the draw on hubs.
arrival_flags() {
  case "$1" in
    I1) echo "--stream_order uniform --stream_hot 0 --batch_gamma 1" ;;
    I2) echo "--stream_order bursty --stream_shape alternating --stream_hot 3 --batch_gamma 1.5" ;;
    *)  echo "unknown arrival model: $1" >&2; exit 2 ;;
  esac
}

# LANCE runs with the flags every other LANCE measurement in this project
# uses. One row per window and one probe mode, as in the deletion study:
# molt_lookup_mode_t is three trades and all three are worth measuring on a
# lookup, but the delete has one kernel per path and no such choice.
LANCE_FLAGS="--inline_low_degree 1 --partition 1 --iceberg 1 --sector 1 --deep_levels 1 --rmm_pool"

# Four devices, two baselines each except Gunrock, which runs alone because
# its slab pool is allocated eagerly at 8 GiB and would crowd a neighbour.
# Within a group the baselines run one after the other, never together, so a
# row is never measured on a device that is serving someone else. Same map as
# the lookup and deletion studies, so the insert_ms columns are comparable
# across all three.
declare -A GPU=( [MOLT]=0 [HORNET]=0 [GPMA]=1 [LPMA]=1 [CUSTINGER]=2 [FAIMGRAPH]=2 [GUNROCK]=3 )
GROUP0="MOLT HORNET"
GROUP1="GPMA LPMA"
GROUP2="CUSTINGER FAIMGRAPH"
GROUP3="GUNROCK"

# A FIGURE IN THE PAPER IS A NAMED SET OF CELLS. Writing those cells out by
# hand every time is how a figure ends up plotted from flags that are not the
# ones its caption claims, so --figure names the set instead and the figure
# number goes into every log name and log header. See z_tmp for the list.
#
# A figure owns the arrival model and the window count and nothing else.
# --scales, --pcts, --edge_factor, --graphs and --only stay overridable, so a
# cell can be narrowed or rerun; --arrivals picks one model out of the two.
# There is no way to pass the four raw arrival flags here, so unlike
# run_insertion.sh there is nothing to refuse: I1 and I2 are the only
# configurations this script can produce.
FIGURE=""

# Figure 2 is the sliding window under both arrival models, at GPMA's own
# three slide sizes.
#
# WHY --pcts 100 AND NOT A LADDER OF PERCENTAGES. Their stream drains: "until
# there are no new edges left in the stream", and they start "with the initial
# subgraph consisting of each dataset's first half of total edges". Only
# --pcts 100 drains ours, so it is the single percentage this figure uses and
# the slide size is the axis instead.
#
# WHY 5000, 500 AND 50. Their slide is 0.01%, 0.1% and 1% of the whole
# dataset, and their live graph is half the dataset, so the slide is 0.02%,
# 0.2% and 2% of what is actually resident and the window drains in 5000, 500
# and 50 slides. At --pcts 100 our slide is 100%/windows of our base, so those
# same three window counts give the same slide fraction of the live graph AND
# the same number of slides.
apply_figure() {
  case "$1" in
    2)
      SCALES="22 23 24 25 26 27"
      PCTS="100"
      WINDOWS="5000 500 50"
      ARRIVALS="I1 I2"
      FUSES="1"
      ;;
    *) echo "unknown figure: $1; this script serves Figure 2 only" >&2; exit 2 ;;
  esac
}

# A FIRST PASS, so that a flag written after --figure still overrides the
# preset rather than being silently discarded.
for _i in $(seq 1 $#); do
  if [ "$(eval echo "\${$_i}")" = "--figure" ]; then
    _j=$((_i + 1))
    FIGURE="$(eval echo "\${$_j}")"
    apply_figure "${FIGURE}"
  fi
done

while [ $# -gt 0 ]; do
  case "$1" in
    --scales)   SCALES="$2"; shift 2 ;;
    --pcts)     PCTS="$2"; shift 2 ;;
    --arrivals) ARRIVALS="$2"; shift 2 ;;
    --fuses)    FUSES="$2"; shift 2 ;;
    --windows)  WINDOWS="$2"; shift 2 ;;
    --edge_factor) EDGE_FACTOR="$2"; shift 2 ;;
    --only)     ONLY="$2"; shift 2 ;;
    # NOTE 2026-10-02: the first device of the --only spread. Ignored without
    # --only, since the groups own fixed devices.
    --device)   START_DEV="$2"; shift 2 ;;
    --cap)      CAP="$2"; shift 2 ;;
    --graphs)   GRAPH_DIR="$2"; shift 2 ;;
    # NOTE 2026-10-03: where the logs go, so a real-world sweep can sit in
    # logs/real-world beside the R-MAT logs. Default unchanged.
    --log_dir)  LOGS="$2"; shift 2 ;;
    # Consumed in the first pass above; accepted here so it is not an error.
    --figure)   FIGURE="$2"; shift 2 ;;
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
  # NOTE 2026-10-03: smallest file first, as run_insertion.sh, so the largest
  # dataset cannot spend a baseline's 1 hr budget before the small ones run.
  # ORIGINAL:
  #   for f in "${GRAPH_DIR}"/*; do
  for f in $(ls -Sr "${GRAPH_DIR}"/*); do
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

# NOTE 2026-10-02: the build step removed. This script was the only runner
# that compiled its own targets; run_insertion.sh and the rest assume the tree
# is already built and measure what is there. Rebuilding here is not free
# either, since a touched header under src/ invalidates libcugraph and the
# sweep then waits on a full library rebuild before its first measurement.
# Build the tree yourself, once, and run the sweeps against it. ORIGINAL:
#   docker exec -e CUDA_VISIBLE_DEVICES=0 "${CONTAINER}" bash -lc "
#     source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
#     cd ${BUILD}
#     cmake .. -GNinja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=ON > /dev/null
#     ninja -j32 MOLT_UPDATE_BENCH HORNET_UPDATE_BENCH CUSTINGER_UPDATE_BENCH \
#                FAIMGRAPH_UPDATE_BENCH GUNROCK_BIGPOOL_UPDATE_BENCH \
#                GPMA_UPDATE_BENCH LPMA_UPDATE_BENCH" || exit 1

# Gunrock's slab pool is a compile-time template argument, so its size cannot
# be a flag. It runs on GUNROCK_BIGPOOL_UPDATE_BENCH, built with
# SLABHASH_LOG_NUM_MEM_BLOCKS=11 for an 8 GiB pool, at every scale rather
# than only the large ones, so all of its rows come from one build. Same
# choice and same size as the lookup, scan and deletion studies.
gunrock_bin() { echo "GUNROCK_BIGPOOL_UPDATE_BENCH"; }

# A COLD GPU IS A SLOW GPU. The first kernel of a process pays for the clocks
# ramping from idle, and a slide at these window sizes is a few
# milliseconds, so a cold start is a large fraction of the measurement. The
# per-window structure cannot absorb it, because the ramp is per device and
# not per structure. So one short real workload is run on the device first,
# at a scale small enough to cost seconds, and its output is discarded.
# NOTE 2026-10-02: the warm-up now runs the baseline's OWN binary, not MOLT's
# for everyone. Running MOLT_UPDATE_BENCH to warm another baseline warmed the
# device clocks but not that baseline's CUDA context, kernel load and
# first-touch, so its first (smallest) cell still paid a cold start. Warming
# each baseline with its own binary removes that artifact. ORIGINAL ran
# ./MOLT_UPDATE_BENCH here unconditionally with ${LANCE_FLAGS}.
warm_up() {
  local dev="$1"; local b="$2"
  local bin extra=""
  if [ "${b}" = "MOLT" ]; then bin="MOLT_UPDATE_BENCH"; extra="${LANCE_FLAGS}"
  elif [ "${b}" = "GUNROCK" ]; then bin="$(gunrock_bin)"
  else bin="${b}_UPDATE_BENCH"; fi
  docker exec -e CUDA_VISIBLE_DEVICES="${dev}" "${CONTAINER}" bash -lc "
    source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
    cd ${BUILD}
    export LD_PRELOAD=${BUILD}/libcugraph.so
    timeout 300 ./${bin} --rmat_scale 20 --rmat_edge_factor 16 \
      --pcts 1 --windows 2 ${extra}" > /dev/null 2>&1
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
    # starts on a device whose clocks have already dropped back. Warmed with the
    # baseline's own binary so its context and kernels are hot, not just clocks.
    warm_up "${dev}" "${b}"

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
       for nw in ${WINDOWS}; do
        for a in ${ARRIVALS}; do
          for fu in ${FUSES}; do
            # The five systems with two entry points cannot fuse, so a
            # second pass over --fuses would re-measure the same thing under
            # a different log name. Only the two PMAs take the axis.
            if [ "${fu}" = "0" ]; then
              case " GPMA LPMA " in *" ${b} "*) ;; *) continue ;; esac
            fi

            local __rem=$(( __deadline - $(date +%s) ))
            if [ ${__rem} -le 0 ]; then
              echo "${b} ${tag} p${p} w${nw} ${a}/fuse${fu} SKIPPED (1h total budget spent)"
              continue
            fi

            local af; af="$(arrival_flags "${a}")"
            local log="${LOGS}/figure${FIGURE:-x}_${b}_${tag}_p${p}_w${nw}_${a}_fuse${fu}_${STAMP}.log"
            {
              echo "# $(date -Is) figure=${FIGURE:-none} baseline=${b} graph=${tag}" \
                   "pct=${p} arrival=${a} fuse=${fu} windows=${nw}" \
                   "edge_factor=${EDGE_FACTOR} device=${dev} flags=\"${af}\""
            } > "${log}"
            local common="${graph_args} --pcts \"${p}\" --windows ${nw} \
              ${af} --fuse ${fu}"
            if [ "${b}" = "MOLT" ]; then
              docker exec -e CUDA_VISIBLE_DEVICES="${dev}" "${CONTAINER}" bash -lc "
                source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
                cd ${BUILD}
                export LD_PRELOAD=${BUILD}/libcugraph.so
                timeout ${__rem} ./MOLT_UPDATE_BENCH ${common} ${LANCE_FLAGS}" \
                >> "${log}" 2>&1
            else
              bin="${b}_UPDATE_BENCH"
              [ "${b}" = "GUNROCK" ] && bin="$(gunrock_bin)"
              # NOTE/FIXME 2026-10-04: NEVER turn HORNET_DEDUP_GRAPH on. With
              # Hornet's removeGraphDuplicates=true, hornet.insert inserts
              # nothing (scale 8: live 2194 -> 10 over 10 slides, ok=0 every
              # slide); with it off, ok=1 and drift=0. Batch dedup stays on.
              # Only HORNET_UPDATE_BENCH reads it. ORIGINAL:
              #   docker exec -e CUDA_VISIBLE_DEVICES="${dev}" "${CONTAINER}" bash -lc "
              docker exec -e CUDA_VISIBLE_DEVICES="${dev}" -e HORNET_DEDUP_GRAPH=0 "${CONTAINER}" bash -lc "
                source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
                cd ${BUILD}
                timeout ${__rem} ./${bin} ${common}" >> "${log}" 2>&1
            fi
            echo "# exit=$? lines=$(grep -c '^UPDATE' "${log}")" >> "${log}"
            echo "${b} ${tag} p${p} w${nw} ${a}/fuse${fu} done," \
                 "$(grep -c '^UPDATE' "${log}") UPDATE lines"
          done
        done
       done
      done
    done
  done
}

# NOTE 2026-10-02: --only now spreads instead of serialising. The four groups
# above pair baselines so that a FULL sweep fits on four devices, and they are
# unchanged and still the default. But a sweep narrowed to a subset inherited
# that pairing, so `--only "MOLT HORNET"` ran two baselines one after the other
# on device 0 while five devices sat idle. When a subset is named it gets one
# device each instead, which keeps the only property that mattered -- no two
# baselines on a device at once -- and finishes in the time of the slowest one.
# ORIGINAL: the four lines below ran unconditionally.
if [ -n "${ONLY}" ]; then
  # NOTE 2026-10-02: --device is where the spread starts, so that a second
  # invocation can be put on free devices while a first is still running.
  # Without it two separate `--only MOLT` and `--only HORNET` calls would both
  # land on device 0 and measure each other's interference.
  _d="${START_DEV:-0}"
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
