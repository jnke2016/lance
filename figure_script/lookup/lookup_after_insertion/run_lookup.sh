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
# WHAT PRECEDED THE PROBE IS THE OTHER HALF OF THE EXPERIMENT. --history
# insert grows the graph window by window, so probe cost mixes size with
# history and the two cannot be separated. --history slide expires a window's
# worth of the base before admitting each window, so the live edge count is
# the same at every probe and history is the only thing that moves: the last
# probe sees a graph the size of the first that shares no edge with it. See
# the note on --lookup_history in bench_args.h.
#
#   ./run_lookup.sh                      # scales 24 and 25, the full grid
#   ./run_lookup.sh --figure 4           # the figure this directory produces
#   ./run_lookup.sh --scales 24
#   ./run_lookup.sh --pcts "0.1 1 10"
#   ./run_lookup.sh --mixes hits --draws edge
#   ./run_lookup.sh --only MOLT
#   ./run_lookup.sh --queries 262144
#   ./run_lookup.sh --history slide           # probe a churned structure
#   ./run_lookup.sh --arrivals "I1 I2"        # the two named arrival models
#   ./run_lookup.sh --hot 1.0                 # hot and quiet windows
#   ./run_lookup.sh --order bursty            # correlated arrival order
#   ./run_lookup.sh --graphs ../../../../real-world-datasets
#   ./run_lookup.sh --graphs DIR --scales ""   # datasets only
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOGS="${HERE}/logs"
# Three levels up from figure_script/<experiment>/<dir> is the repository root.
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
PCTS="0.1 1 10 40 80"
MIXES="hits misses mixed"
DRAWS="edge vertex"
# WHICH POPULATION A QUERY IS DRAWN FROM, the third axis of the query set.
# NOTE 2026-10-01: added. --lookup_from has always been a bench flag and this
# script never passed it, so every row in results/ carries the bench default,
# which is `both`. Passing it explicitly leaves that unchanged and makes the
# axis reachable. ORIGINAL: neither the variable nor the flag existed.
FROMS="both"
WINDOWS=10
EDGE_FACTOR=16
QUERIES=1048576
# HOW THE BATCH ARRIVES, two independent knobs.
#   --hot X    sets the window SIZES. 0 gives near-equal windows; higher
#              concentrates mass into the early ones, so some windows are
#              hot bursts and the rest are quiet. Every row carries
#              window_pct and period=hot|quiet so the split is readable
#              off the output rather than inferred.
#   --order O  sets WHICH edges share a window. uniform gives every edge its
#              own random timestamp, so a window is a random subset of the
#              batch and consecutive edges touch unrelated vertices. bursty
#              wakes a VERTEX at a random time and lets it bring its edges,
#              so a hub delivers its whole neighbourhood at once. Every row
#              carries edges_per_src and top_src_share, which is how you
#              check the burst is actually there.
#   --shape S  sets whether the window sizes rise monotonically through the
#              stream or alternate hot and quiet. NOTE 2026-10-01: added
#              because the benches have always parsed --stream_shape and this
#              script never passed it, so every row so far carries the
#              default. ORIGINAL: neither the variable nor the flag existed.
#   --gamma G  the arrival rate's shape parameter, likewise never passed.
STREAM_HOT=0
STREAM_ORDER=uniform
STREAM_SHAPE=monotone
BATCH_GAMMA=1
# WHAT THE STRUCTURE HAS BEEN THROUGH BEFORE THE PROBE; see the header.
# insert is the default because it is what every row already in results/ was
# measured with.
HISTORY=insert
# Set by --figure, which is a named preset rather than a knob: it labels the
# run with the paper figure it produces and fills in the grid that figure
# needs. Empty means no figure, and the defaults above stand.
FIGURE=""
ARRIVALS=""
ONLY=""
# NOTE 2026-10-02: CAP is now a 1 hr TOTAL wall-clock budget PER BASELINE
# (ORIGINAL was a per-cell timeout). See run_group for the deadline logic.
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
# NOTE 2026-10-03: --deep_levels 1 added; scale 25 under burst stopped on the
# level cap without it. ORIGINAL:
#   LANCE_FLAGS="--inline_low_degree 1 --partition 1 --iceberg 1 --sector 1 --rmm_pool --lookup_mode all"
LANCE_FLAGS="--inline_low_degree 1 --partition 1 --iceberg 1 --sector 1 --deep_levels 1 --rmm_pool --lookup_mode all"

# Hornet once, scanning. It ships no way to sort a vertex's block: its only
# sorting entry points, getCSR and getCOO, flatten the graph into a fresh COO
# and sort that copy, so a searchable Hornet would mean rebuilding the graph
# after every window. See the README.
# Four devices, two baselines each except Gunrock, which runs alone because
# its slab pool is allocated eagerly at 8 GiB and would crowd a neighbour.
# Within a group the baselines run one after the other, never together, so a
# row is never measured on a device that is serving someone else.
# NOTE 2026-10-04: real-world rerun on two devices, LANCE with Hornet; cuStinger
# and LPMA left out (no data, wrong results). ORIGINAL:
#   declare -A GPU=( [MOLT]=0 [HORNET]=0 [GPMA]=1 [LPMA]=1 [CUSTINGER]=2 [FAIMGRAPH]=2 [GUNROCK]=3 )
#   GROUP0="MOLT HORNET"
#   GROUP1="GPMA LPMA"
#   GROUP2="CUSTINGER FAIMGRAPH"
#   GROUP3="GUNROCK"
declare -A GPU=( [MOLT]=0 [HORNET]=0 [GPMA]=1 [FAIMGRAPH]=1 [GUNROCK]=1 )
GROUP0="MOLT HORNET"
GROUP1="GPMA FAIMGRAPH GUNROCK"

# THE TWO ARRIVAL MODELS THE WHOLE PAPER USES, named so that a figure asks for
# a model instead of restating four flags. The same two definitions appear in
# run_insertion.sh and run_update.sh; a row is only comparable across the
# studies because all three write the identical values.
apply_arrival() {
  case "$1" in
    I1) STREAM_ORDER=uniform; STREAM_SHAPE=monotone;    STREAM_HOT=0; BATCH_GAMMA=1 ;;
    I2) STREAM_ORDER=bursty;  STREAM_SHAPE=alternating; STREAM_HOT=3; BATCH_GAMMA=1.5 ;;
    *)  echo "unknown arrival model: $1" >&2; exit 2 ;;
  esac
}

# Figure 4 is the edge existence check on a structure that has been mutated,
# which is the survey's query (PVLDB 18(3):599-612, Figures 8(a) and 8(b))
# asked of a graph that has been churned rather than of the one it was built
# from. --history slide holds the live edge count at the base size throughout,
# so the fifty probes differ in history and in nothing else.
#
# FIFTY SLIDES, 1% OF THE BASE EACH. Ten gives too few points to read a trend
# off and five thousand, the finest Figure 2 sweeps, would not finish: this
# bench probes after EVERY window, so the slide count multiplies a million
# queries by seven baselines by two arrival models.
#
# BOTH DRAWS, because they are the survey's two: a pair drawn with equal
# probability over the vertex set is its uniform workload, and a major drawn
# from the edge list is its skewed one, where P(v) follows the degree.
#
# THE ANSWER MUST NOT MOVE WITH THE X AXIS, which is what fixes --pcts at 50
# and --lookup_from at base. A base hit is present at every window and a miss
# is absent at every window, so `mixed` over the base half gives both probe
# paths with both answers constant. The two alternatives both fail that test.
# A BATCH hit has an arrival ramp: at window 0 only a fiftieth of the batch
# exists, so a batch-hit set answers mostly absent early and mostly present
# late, and the answer mix would ride the same axis as the history. And at
# --pcts 100 the plan takes the whole base, so no pair drawn from the base
# survives every window and a base hit cannot exist at all; raising --windows
# does not help, since the plan's total is the stream's total however it is
# cut. 50 leaves half the base unexpired, which is the pool the hit half is
# drawn from.
apply_figure() {
  case "$1" in
    4)
      SCALES="22 23 24 25 26 27"
      PCTS="50"
      WINDOWS=50
      MIXES="mixed"
      DRAWS="edge vertex"
      FROMS="base"
      HISTORY=slide
      ARRIVALS="I1 I2"
      ;;
    *) echo "unknown figure: $1; this script serves Figure 4 only" >&2; exit 2 ;;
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
    --mixes)   MIXES="$2"; shift 2 ;;
    --draws)   DRAWS="$2"; shift 2 ;;
    --froms)   FROMS="$2"; shift 2 ;;
    --windows) WINDOWS="$2"; shift 2 ;;
    --queries) QUERIES="$2"; shift 2 ;;
    --hot)     STREAM_HOT="$2"; shift 2 ;;
    --order)   STREAM_ORDER="$2"; shift 2 ;;
    --shape)   STREAM_SHAPE="$2"; shift 2 ;;
    --gamma)   BATCH_GAMMA="$2"; shift 2 ;;
    --history) HISTORY="$2"; shift 2 ;;
    --figure)  FIGURE="$2"; shift 2 ;;
    --arrivals) ARRIVALS="$2"; shift 2 ;;
    --edge_factor) EDGE_FACTOR="$2"; shift 2 ;;
    --only)    ONLY="$2"; shift 2 ;;
    # NOTE: first device of the --only spread, mirroring run_update.sh, so a
    # LANCE-only sweep can be pinned to a free GPU instead of landing on 0.
    --device)  START_DEV="$2"; shift 2 ;;
    --cap)     CAP="$2"; shift 2 ;;
    --graphs)  GRAPH_DIR="$2"; shift 2 ;;
    # NOTE 2026-10-04: added, so a real-world run keeps its own log directory.
    --log_dir) LOGS="$2"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

# THE GUARD KEYS ON ARRIVALS AND NOT ON FIGURE, because ARRIVALS is what makes
# a named model own the four flags: apply_arrival writes their values at the
# bottom of this script for every entry in the list, whether the list came
# from --figure or straight from --arrivals. Keyed on FIGURE it would let
# `--arrivals I2 --gamma 2` through and then discard the 2. Which graph the
# model runs on is a different question, so --scales, --edge_factor, --graphs,
# --pcts and the query flags stay free.
if [ -n "${ARRIVALS}" ] && [ -n "${_saw_arrival_flag:-}" ]; then
  echo "${_saw_arrival_flag} cannot be combined with a named arrival model:" >&2
  echo "the model is I1 or I2 and not a mix of the two. Drop ${_saw_arrival_flag}," >&2
  echo "or drop --figure and --arrivals and set all four flags yourself." >&2
  exit 2
fi

case "${HISTORY}" in
  insert|slide) ;;
  *) echo "--history is insert or slide, not ${HISTORY}" >&2; exit 2 ;;
esac

mkdir -p "${LOGS}"
STAMP="$(date +%Y%m%d_%H%M%S)"

# One token per graph. R-MAT first so the synthetic ladder is on the record
# before any dataset runs, and so an early abort still leaves the comparable
# rows on disk.
TARGETS=""
for s in ${SCALES}; do TARGETS="${TARGETS} rmat:${s}"; done
if [ -n "${GRAPH_DIR}" ]; then
  # NOTE 2026-10-04: smallest file first, so the small graphs are on the record
  # before the large ones spend the budget. ORIGINAL:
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

# NOTE 2026-10-02: the build step removed, as in every other runner. A runner
# measures what is on disk; it does not decide when to compile. Build the tree
# yourself with ./build.sh libcugraph, once, and run the sweeps against it.
# ORIGINAL:
#   docker exec -e CUDA_VISIBLE_DEVICES=0 "${CONTAINER}" bash -lc "
#     source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
#     cd ${BUILD}
#     cmake .. -GNinja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=ON > /dev/null
#     ninja -j32 MOLT_LOOKUP_BENCH HORNET_LOOKUP_BENCH CUSTINGER_LOOKUP_BENCH \
#                FAIMGRAPH_LOOKUP_BENCH GUNROCK_BIGPOOL_LOOKUP_BENCH \
#                GPMA_LOOKUP_BENCH LPMA_LOOKUP_BENCH" || exit 1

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

    # NOTE 2026-10-02: one 1 hr TOTAL wall-clock budget per baseline, spanning
    # BOTH arrival models. The arrival loop at the bottom calls run_group once
    # per model (I1, then I2), so a per-call local would give each its own hour
    # (2 h per baseline). The deadline is persisted in a per-baseline file keyed
    # by STAMP: the first model creates it, the second reads it, so I1+I2 share
    # the hour. Each cell runs under `timeout <remaining>`; once the hour is
    # gone the baseline's remaining cells are skipped rather than started.
    local __dlf="${LOGS}/.deadline_${b}_${STAMP}"
    local __deadline
    if [ -s "${__dlf}" ]; then
      __deadline=$(cat "${__dlf}")
    else
      __deadline=$(( $(date +%s) + CAP ))
      echo "${__deadline}" > "${__dlf}"
    fi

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
            # NOTE 2026-10-01: a fourth loop level, over --lookup_from. It is
            # the innermost so that the three outer loops keep the order they
            # had and an existing log name still sorts the same way.
            for fr in ${FROMS}; do
            local __rem=$(( __deadline - $(date +%s) ))
            if [ ${__rem} -le 0 ]; then
              echo "${b} ${tag} p${p} ${mx}/${dr}/${fr} SKIPPED (1h total budget spent)"
              continue
            fi
            # NOTE 2026-10-01: the log name carries the figure, the arrival
            # model and the history, because a run under --figure 4 and a run
            # under the defaults differ in all three and used to produce the
            # same filename. ORIGINAL:
            #   local log="${LOGS}/${b}_${tag}_p${p}_${mx}_${dr}_${STREAM_ORDER}_${STAMP}.log"
            local log="${LOGS}/figure${FIGURE:-x}_${b}_${tag}_p${p}_${mx}_${dr}_${fr}\
_${ARRIVAL:-${STREAM_ORDER}}_${HISTORY}_${STAMP}.log"
            # NOTE 2026-10-01: --stream_shape, --batch_gamma and
            # --lookup_history appended. The first two were parsed by every
            # bench and never passed by this script; the third is new. The
            # three preceding flags are unchanged. ORIGINAL:
            #   --stream_hot ${STREAM_HOT} --stream_order ${STREAM_ORDER}
            local stream="--stream_hot ${STREAM_HOT} --stream_order ${STREAM_ORDER} \
              --stream_shape ${STREAM_SHAPE} --batch_gamma ${BATCH_GAMMA} \
              --lookup_history ${HISTORY}"
            {
              echo "# $(date -Is) figure=${FIGURE:-none} baseline=${b} graph=${tag}" \
                   "pct=${p} mix=${mx} draw=${dr} from=${fr} windows=${WINDOWS}" \
                   "queries=${QUERIES} arrival=${ARRIVAL:-none} history=${HISTORY}" \
                   "hot=${STREAM_HOT} order=${STREAM_ORDER} shape=${STREAM_SHAPE}" \
                   "gamma=${BATCH_GAMMA} edge_factor=${EDGE_FACTOR} device=${dev}"
            } > "${log}"
            if [ "${b}" = "MOLT" ]; then
              docker exec -e CUDA_VISIBLE_DEVICES="${dev}" "${CONTAINER}" bash -lc "
                source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
                cd ${BUILD}
                export LD_PRELOAD=${BUILD}/libcugraph.so
                timeout ${__rem} ./MOLT_LOOKUP_BENCH ${graph_args} \
                  --pcts \"${p}\" --windows ${WINDOWS} \
                  --queries ${QUERIES} --lookup_mix ${mx} --lookup_draw ${dr} --lookup_from ${fr} \
                  ${stream} \
                  ${LANCE_FLAGS}" >> "${log}" 2>&1
            else
              bin="${b}_LOOKUP_BENCH"
              [ "${b}" = "GUNROCK" ] && bin="$(gunrock_bin)"
              docker exec -e CUDA_VISIBLE_DEVICES="${dev}" "${CONTAINER}" bash -lc "
                source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
                cd ${BUILD}
                timeout ${__rem} ./${bin} ${graph_args} \
                  --pcts \"${p}\" --windows ${WINDOWS} \
                  --queries ${QUERIES} --lookup_mix ${mx} --lookup_draw ${dr} --lookup_from ${fr} \
                  ${stream}" >> "${log}" 2>&1
            fi
            echo "# exit=$? lines=$(grep -c '^LOOKUP' "${log}")" >> "${log}"
            echo "${b} ${tag} p${p} ${mx}/${dr}/${fr} done, $(grep -c '^LOOKUP' "${log}") LOOKUP lines"
            done
          done
        done
      done
    done
  done
}

# NOTE 2026-10-01: the four groups were launched once; they are now launched
# once per arrival model, because a figure asks for I1 and I2 and the four
# arrival flags cannot hold two models at the same time. With no model named
# the loop runs exactly once with whatever the flags say, which is the old
# behaviour. ORIGINAL:
#   run_group 0 ${GROUP0} &
#   run_group 1 ${GROUP1} &
#   run_group 2 ${GROUP2} &
#   run_group 3 ${GROUP3} &
#   wait
# NOTE 2026-10-02: --only spreads instead of serialising. The four groups
# above are unchanged and still the default. A sweep narrowed to a subset used
# to inherit the pairing, so `--only "MOLT HORNET"` ran them one after the
# other on device 0 while three devices sat idle. A named subset now gets a
# device each, which keeps the only property that mattered: no two baselines
# on a device at once. ORIGINAL: the body was the four run_group lines only.
sweep_one() {
  if [ -n "${ONLY}" ]; then
    local _d="${START_DEV:-0}"
    for _b in ${ONLY}; do
      if [ -z "${GPU[${_b}]+x}" ]; then
        echo "unknown baseline in --only: ${_b}" >&2
        exit 2
      fi
      run_group "${_d}" "${_b}" &
      _d=$((_d + 1))
    done
  else
    # NOTE 2026-10-04: two groups, see the GPU map. ORIGINAL:
    #   run_group 0 ${GROUP0} &
    #   run_group 1 ${GROUP1} &
    #   run_group 2 ${GROUP2} &
    #   run_group 3 ${GROUP3} &
    run_group 0 ${GROUP0} &
    run_group 1 ${GROUP1} &
  fi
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
  # four device groups, and two models at once would put two baselines on one
  # device.
  sweep_one
done

# NOTE 2026-10-04: collect.py not run. ORIGINAL:
#   python3 "${HERE}/collect.py"
