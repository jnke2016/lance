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
#   ./run_pagerank.sh --figure 6          # the figure this directory produces
#   ./run_pagerank.sh --scales 24
#   ./run_pagerank.sh --pcts "0.1 1 10"
#   ./run_pagerank.sh --windows 5
#   ./run_pagerank.sh --only MOLT
#   ./run_pagerank.sh --verify            # also check the ranks against a reference
#   ./run_pagerank.sh --arrivals "I1 I2"  # the two named arrival models
#   ./run_pagerank.sh --order bursty      # correlated arrival order
#   ./run_pagerank.sh --graphs ../../../real-world-datasets
#   ./run_pagerank.sh --graphs DIR --scales ""   # datasets only
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOGS="${HERE}/logs"
# NOTE 2026-10-01: the repository root is derived and the container is read
# from the environment, matching ../lookup/lookup_after_insertion. An absolute
# path and a container name are machine-specific and do not belong in a
# committed file. ORIGINAL:
#   ROOT=<absolute path to>/dynamic_datastructure_baselines/LANCE/cpp
#   CONTAINER=<the container name>
#   CONDA_ENV=ppopp-dynamic-graph
# Two levels up from figure_script/<dir> is the repository root.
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
ONLY=""
VERIFY=""
# NOTE 2026-10-02: CAP is now a 1 hr TOTAL wall-clock budget PER BASELINE
# (ORIGINAL was a per-cell timeout). See run_one for the deadline logic.
CAP=3600
# NOTE 2026-10-06: per-baseline budget, estimated from the 2026-10-03 trend
# scaled to 50 iterations; the 1 h CAP cut off faimGraph, GPMA and Gunrock.
# --cap still overrides all six. ORIGINAL: every baseline used CAP=3600.
declare -A CAP_B=( [MOLT]=3600 [HORNET]=3600 [CUSTINGER]=3600 [FAIMGRAPH]=9000 [GPMA]=9000 [GUNROCK]=14400 )
# NOTE 2026-10-06: cells that crashed on 2026-10-03 (not budget cuts) are not
# rerun. ORIGINAL: no skip list.
SKIP_CELLS="GPMA:s26 CUSTINGER:s27 HORNET:s27:p10"

# HOW THE BATCH ARRIVES. NOTE 2026-10-01: added. Every bench here has always
# parsed these four, and this script never passed any of them, so every row in
# results/ carries the four defaults below. Passing them explicitly leaves that
# unchanged and makes the axis reachable, which is what Figure 6 needs.
# ORIGINAL: none of the four variables nor the flags existed.
#   --hot X    window SIZES. 0 gives near-equal windows, higher concentrates
#              mass into some windows and starves the rest.
#   --order O  WHICH edges share a window. uniform gives every edge its own
#              random timestamp; bursty wakes a VERTEX and lets it bring its
#              whole neighbourhood at once.
#   --shape S  monotone sizes, or hot and quiet alternating.
#   --gamma G  how hard the batch itself leans on hubs.
STREAM_HOT=0
STREAM_ORDER=uniform
STREAM_SHAPE=monotone
BATCH_GAMMA=1

# Set by --figure, which is a named preset rather than a knob: it labels the
# run with the paper figure it produces and fills in the grid that figure
# needs. Empty means no figure, and the defaults above stand.
FIGURE=""
ARRIVALS=""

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

# EVERY BASELINE RUNS THE PAGERANK ITS OWN AUTHORS WROTE. Damping and the
# iteration count are the two parameters that mean the same thing everywhere,
# so both are pinned here.
#
# NOTE: the iteration count is now exact. Each bench used to return as soon as
# its own stop test fired, so Hornet quit near 16 iterations and LANCE near 45
# on the same graph. There is still no shared --pr_threshold, because those
# tests do not share a unit. The loops ignore them and run PR_MAX_ITER
# iterations, which is the count faimGraph already ran. ORIGINAL: no threshold
# was passed and each binary stopped on the constant its authors shipped.
#
# pr_ms is the time for that many iterations. The recurrence is still printed
# beside every row, because the updates themselves are not the same algorithm.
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
# NOTE 2026-11-29: GPUs 0, 4, 5 and 6 are held by other jobs, so only 1, 2, 3
# and 7 are used. Six baselines on four devices run as two --only rounds, so
# FAIMGRAPH and GPMA share 1 and 2 with round-one baselines but never at the
# same time: round 1 "MOLT HORNET CUSTINGER GUNROCK", round 2 "FAIMGRAPH GPMA".
# ORIGINAL:
#   declare -A GPU=( [GPMA]=0 [CUSTINGER]=1 [GUNROCK]=2 [FAIMGRAPH]=3 [MOLT]=4 [HORNET]=5 )
declare -A GPU=( [MOLT]=1 [HORNET]=2 [CUSTINGER]=3 [GUNROCK]=7 [FAIMGRAPH]=1 [GPMA]=2 )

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

# THE TWO ARRIVAL MODELS THE WHOLE PAPER USES, named so that a figure asks for
# a model instead of restating four flags. The same two definitions appear in
# run_insertion.sh, run_update.sh, run_scan.sh and run_lookup.sh; a row is only
# comparable across the studies because all of them write the identical values.
apply_arrival() {
  case "$1" in
    I1) STREAM_ORDER=uniform; STREAM_SHAPE=monotone;    STREAM_HOT=0; BATCH_GAMMA=1 ;;
    I2) STREAM_ORDER=bursty;  STREAM_SHAPE=alternating; STREAM_HOT=3; BATCH_GAMMA=1.5 ;;
    *)  echo "unknown arrival model: $1" >&2; exit 2 ;;
  esac
}

# Figure 6 is PageRank on a structure that has been mutated, which is the
# survey's analytics experiment (PVLDB 18(3):599-612, Figure 9) run on the two
# arrival models rather than on one batch. It is the first figure here that
# measures a consequence rather than the structure itself: Figures 1 to 5 ask
# what an insertion, a scan, a lookup and their variance cost, and this one
# asks whether an algorithm can still run over what is left.
#
# THE CONVERSION IS INSIDE THE NUMBER, which is the whole point and is the
# survey's own rule: "we incorporate the time for transforming data
# representations into latency as penalties". A baseline that must flatten
# itself before it can iterate pays for that here, where in the scan study it
# would not. The split is still reported, so the penalty is visible rather
# than only folded in; see pagerank_report.h.
#
# SIX BASELINES, NOT SEVEN. LPMA's only PageRank is a vendored nvgraph copy
# over a host CSR with no seam where different storage could be substituted,
# so there is no LPMA row to have. BASELINES above already says so.
#
# THE SAME SCALES AND THE SAME LADDER AS FIGURE 3, deliberately. Figure 3's
# scan and this PageRank are both enumeration, one pass against fifty, so
# putting them on identical graphs and identical mutation amounts is what lets
# the two be read together. 40 and 80 are left off the preset rather than
# removed from the script: PageRank runs after EVERY window, so a cell is
# windows times iterations, and the ladder is cumulative on one structure.
#
# THE PLOTTED COLUMN IS pr_Medges_per_s AND NOT total_ms. Each baseline keeps
# the stop constant its own authors chose, PR_FLAGS below pins only the
# damping and the iteration cap, so the six do not run the same number of
# iterations and a total compares different amounts of work. The rate divides
# by live_edges * iters, and it divides into total_ms, so the conversion
# penalty stays inside the number. See pagerank_report.h.
#
# WHAT THIS PROTOCOL CANNOT SEPARATE. The pipeline inserts and never expires,
# so the graph grows as the ladder is walked and PageRank cost mixes size with
# history. That is why the window index is NOT an axis: a later window is both
# more mutated and larger, and the row does not say which moved the time. The
# axis is the percentage and a cell's point is its last window's row; the rest
# are the per-window trace. Fixing that needs the sliding window of Figure 4,
# and no PageRank bench has a deletion path: --lookup_history is read by the
# lookup benches only.
apply_figure() {
  case "$1" in
    6)
      SCALES="22 23 24 25 26 27"
      PCTS="0.1 1 10"
      WINDOWS=10
      ARRIVALS="I1 I2"
      ;;
    *) echo "unknown figure: $1; this script serves Figure 6 only" >&2; exit 2 ;;
  esac
}

# A FIRST PASS, so that a flag written after --figure still overrides the
# preset rather than being silently discarded, and so that an arrival flag
# passed alongside a named model can be refused below. A flag that was passed
# and a flag that was left at its default are indistinguishable after the
# parse loop, which is why the detection has to happen here.
for _i in $(seq 1 $#); do
  case "$(eval echo "\${$_i}")" in
    --figure)
      _j=$((_i + 1))
      FIGURE="$(eval echo "\${$_j}")"
      apply_figure "${FIGURE}"
      ;;
    --order|--shape|--hot|--gamma)
      _saw_arrival_flag="$(eval echo "\${$_i}")"
      ;;
  esac
done

while [ $# -gt 0 ]; do
  case "$1" in
    --scales)  SCALES="$2"; shift 2 ;;
    --pcts)    PCTS="$2"; shift 2 ;;
    --windows) WINDOWS="$2"; shift 2 ;;
    --only)    ONLY="$2"; shift 2 ;;
    --verify)  VERIFY="--verify"; shift ;;
    # NOTE 2026-10-06: --cap also overrides the per-baseline budgets.
    # ORIGINAL: --cap)     CAP="$2"; shift 2 ;;
    --cap)     CAP="$2"; for _k in "${!CAP_B[@]}"; do CAP_B[$_k]="$2"; done; shift 2 ;;
    --graphs)  GRAPH_DIR="$2"; shift 2 ;;
    # NOTE 2026-10-01: the seven below are new; the seven above are unchanged.
    --figure)   FIGURE="$2"; shift 2 ;;
    --arrivals) ARRIVALS="$2"; shift 2 ;;
    --hot)      STREAM_HOT="$2"; shift 2 ;;
    --order)    STREAM_ORDER="$2"; shift 2 ;;
    --shape)    STREAM_SHAPE="$2"; shift 2 ;;
    --gamma)    BATCH_GAMMA="$2"; shift 2 ;;
    --edge_factor) EDGE_FACTOR="$2"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

# THE GUARD KEYS ON ARRIVALS AND NOT ON FIGURE, because ARRIVALS is what makes
# a named model own the four flags: apply_arrival writes their values at the
# bottom of this script for every entry in the list, whether the list came
# from --figure or straight from --arrivals. Keyed on FIGURE it would let
# `--arrivals I2 --gamma 2` through and then discard the 2. Which graph the
# model runs on is a different question, so --scales, --edge_factor, --graphs
# and --pcts stay free.
if [ -n "${ARRIVALS}" ] && [ -n "${_saw_arrival_flag:-}" ]; then
  echo "${_saw_arrival_flag} cannot be combined with a named arrival model:" >&2
  echo "the model is I1 or I2 and not a mix of the two. Drop ${_saw_arrival_flag}," >&2
  echo "or drop --figure and --arrivals and set all four flags yourself." >&2
  exit 2
fi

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
    # NOTE 2026-10-03: it-* left out for now; it will be run later.
    case "$(basename "${f}")" in it-*) continue ;; esac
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

# NOTE 2026-10-02: the build step removed, as in every other runner. A runner
# measures what is on disk; it does not decide when to compile. Build the tree
# yourself with ./build.sh libcugraph, once, and run the sweeps against it.
# ORIGINAL:
#   docker exec -e CUDA_VISIBLE_DEVICES=0 "${CONTAINER}" bash -lc "
#     source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
#     cd ${BUILD}
#     cmake .. -GNinja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=ON > /dev/null
#     ninja -j32 ${TARGETS}" || exit 1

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
  # NOTE 2026-10-02: --only takes a list, as in every other runner, rather
  # than a single name. The old test compared the whole string to one
  # baseline, so `--only "MOLT HORNET"` matched nothing and the sweep ran
  # nothing while reporting success.
  # ORIGINAL: [ -n "${ONLY}" ] && [ "${ONLY}" != "${b}" ] && return 0
  if [ -n "${ONLY}" ]; then
    local wanted=0
    for _o in ${ONLY}; do [ "${_o}" = "${b}" ] && wanted=1; done
    [ "${wanted}" = 1 ] || return 0
  fi
  warm_gpu "${dev}"
  # NOTE 2026-10-02: one 1 hr TOTAL wall-clock budget per baseline, spanning BOTH
  # arrival models. The arrival loop at the bottom calls run_one once per model
  # (I1, then I2), so a per-call local would give each its own hour (2 h per
  # baseline). The deadline is persisted in a per-baseline file keyed by STAMP:
  # the first model creates it, the second reads it, so I1+I2 share the hour.
  # Each cell runs under `timeout <remaining>`; once the hour is gone the
  # baseline's remaining cells are skipped rather than started.
  local __dlf="${LOGS}/.deadline_${b}_${STAMP}"
  local __deadline
  if [ -s "${__dlf}" ]; then
    __deadline=$(cat "${__dlf}")
  else
    # NOTE 2026-10-06: ORIGINAL: __deadline=$(( $(date +%s) + CAP ))
    __deadline=$(( $(date +%s) + ${CAP_B[$b]:-${CAP}} ))
    echo "${__deadline}" > "${__dlf}"
  fi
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
        echo "${b} ${tag} p${p} SKIPPED (total budget spent)"
        continue
      fi
      # NOTE 2026-10-06: skip list, see SKIP_CELLS.
      case " ${SKIP_CELLS} " in
        *" ${b}:${tag} "*|*" ${b}:${tag}:p${p} "*)
          echo "${b} ${tag} p${p} SKIPPED (crashed on 2026-10-03)"; continue ;;
      esac
      # NOTE 2026-10-01: the log name carries the figure and the arrival
      # model, because a run under --figure 6 and a run under the defaults
      # differ in both and used to produce the same filename. ORIGINAL:
      #   local log="${LOGS}/${b}_${tag}_p${p}_${STAMP}.log"
      local log="${LOGS}/figure${FIGURE:-x}_${b}_${tag}_p${p}_${ARRIVAL:-${STREAM_ORDER}}_${STAMP}.log"
      # NOTE 2026-10-01: the four arrival flags, which this script never
      # passed. ORIGINAL: the benches ran at their own four defaults.
      local stream="--stream_hot ${STREAM_HOT} --stream_order ${STREAM_ORDER} \
        --stream_shape ${STREAM_SHAPE} --batch_gamma ${BATCH_GAMMA}"
      {
        echo "# $(date -Is) figure=${FIGURE:-none} baseline=${b} graph=${tag}" \
             "pct=${p} windows=${WINDOWS} arrival=${ARRIVAL:-none}" \
             "hot=${STREAM_HOT} order=${STREAM_ORDER} shape=${STREAM_SHAPE}" \
             "gamma=${BATCH_GAMMA} edge_factor=${EDGE_FACTOR} device=${dev}"
        echo "# pr_delta=${PR_DELTA} pr_max_iter=${PR_MAX_ITER} pr_threshold=per-baseline"
      } > "${log}"
      if [ "${b}" = "MOLT" ]; then
        echo "# binary=MOLT_PAGERANK_BENCH" >> "${log}"
        docker exec -e CUDA_VISIBLE_DEVICES="${dev}" "${CONTAINER}" bash -lc "
          source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
          cd ${BUILD}
          export LD_PRELOAD=${BUILD}/libcugraph.so
          timeout ${__rem} ./MOLT_PAGERANK_BENCH ${graph_args} \
            --pcts \"${p}\" --windows ${WINDOWS} ${stream} ${PR_FLAGS} ${LANCE_FLAGS} ${VERIFY}" >> "${log}" 2>&1
      else
        local bin="${b}_PAGERANK_BENCH"
        [ "${b}" = "GUNROCK" ] && bin="${GUNROCK_BIN}"
        echo "# binary=${bin}" >> "${log}"
        docker exec -e CUDA_VISIBLE_DEVICES="${dev}" "${CONTAINER}" bash -lc "
          source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
          cd ${BUILD}
          timeout ${__rem} ./${bin} ${graph_args} \
            --pcts \"${p}\" --windows ${WINDOWS} ${stream} ${PR_FLAGS} ${VERIFY}" >> "${log}" 2>&1
      fi
      echo "# exit=$? lines=$(grep -c '^PAGERANK' "${log}")" >> "${log}"
      echo "${b} ${tag} p${p} ${ARRIVAL:-none} done, $(grep -c '^PAGERANK' "${log}") PAGERANK lines"
    done
  done
}

# NOTE 2026-10-01: the baselines were launched once; they are now launched
# once per arrival model, because a figure asks for I1 and I2 and the four
# arrival flags cannot hold two models at the same time. With no model named
# the loop runs exactly once with whatever the flags say, which is the old
# behaviour. ORIGINAL:
#   for b in ${HAVE}; do
#     run_one "${b}" &
#   done
#   wait
sweep_one() {
  # NOTE 2026-10-02: a name not in the GPU map is refused rather than
  # silently skipped, so a typo in --only cannot look like an empty result.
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
}

for _arr in ${ARRIVALS:-_}; do
  if [ "${_arr}" = "_" ]; then
    ARRIVAL=""
  else
    apply_arrival "${_arr}"
    ARRIVAL="${_arr}"
  fi
  # The models run one after the other and not together: each one wants all
  # six devices, and two models at once would put two baselines on one device.
  sweep_one
done

# NOTE 2026-11-29: collect.py is not run from here. ORIGINAL:
#   python3 "${HERE}/collect.py"
