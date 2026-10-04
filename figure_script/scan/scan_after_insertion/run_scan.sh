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
#   ./run_scan.sh --figure 3            # Figure 3: mixed update/scan batches
#   ./run_scan.sh --figure 3 --arrivals I2
#   ./run_scan.sh --figure 3 --ratios 50
#   ./run_scan.sh --figure 3 --scales 24 --only MOLT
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
# NOTE 2026-10-02: the build path is derived and the container is read from the
# environment, as in every other runner. A hard-coded absolute path and a
# machine-local container name are not something to commit. ORIGINAL:
#   BUILD=<absolute path to>/dynamic_datastructure_baselines/LANCE/cpp/build
#   CONTAINER=<the container name>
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
WINDOWS=10
EDGE_FACTOR=16

# THE INSERTION PROTOCOL THE SCAN IS MEASURED ON TOP OF. A scan is a scan of
# whatever the stream built, so these four flags decide the structure the scan
# traverses even though none of them touches the scan itself. There are two
# settings and no third, the same two the insertion study uses:
#
#   I1  --stream_order uniform --stream_hot 0 --batch_gamma 1
#   I2  --stream_order bursty --stream_shape alternating --stream_hot 3 --batch_gamma 1.5
#
# I1 is the default and is what every scan number already in logs/ was taken
# with. See figure_script/Insertion/insertion_memory_and_runtime/README.md for
# what each flag does and for the measured separation between the two cells.
STREAM_HOT=0
STREAM_ORDER=uniform
STREAM_SHAPE=monotone
BATCH_GAMMA=1
ONLY=""
VERIFY=""
# NOTE 2026-10-02: CAP is now a 1 hr TOTAL budget PER BASELINE, not per cell. A
# baseline's cells share one hour of wall clock; once it is spent the rest are
# skipped. ORIGINAL: CAP was the per-cell timeout, so a figure could run for
# (number of cells) x 1 hr. --cap still overrides it.
CAP=3600

# THE MIXED BATCH. Empty means the scan is of the whole graph, which is every
# scan measurement taken before Figure 3 and is still the default. A value is
# the UPDATE share of a batch in percent, so a window's insertions are
# accompanied by window_E * (100 - R) / R scans of uniformly drawn vertices.
# See the README and scan_sample.h for what the ratio counts.
RATIOS=""

# The two arrival models, named rather than spelled out, because a figure that
# names its own cells cannot be plotted from flags its caption does not claim.
# Same two the insertion and update studies use, so a window here and a window
# there are the same stream. Empty means the four raw flags above are used as
# given, which is how this script behaved before --figure existed.
ARRIVALS=""
arrival_flags() {
  case "$1" in
    I1) echo "--stream_order uniform --stream_shape monotone --stream_hot 0 --batch_gamma 1" ;;
    I2) echo "--stream_order bursty --stream_shape alternating --stream_hot 3 --batch_gamma 1.5" ;;
    *)  echo "unknown arrival model: $1" >&2; exit 2 ;;
  esac
}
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

# Applies to every baseline, not only LANCE, since the stream is generated by
# graph_source and read identically by all seven.
stream_args() {
  echo "--stream_hot ${STREAM_HOT} --stream_order ${STREAM_ORDER}" \
       "--stream_shape ${STREAM_SHAPE} --batch_gamma ${BATCH_GAMMA}"
}

# A FIGURE IN THE PAPER IS A NAMED SET OF CELLS, and the figure number goes
# into every log name and log header so a row can be traced back to the
# caption it was plotted under. See z_tmp for the list.
#
# A figure owns the arrival model, the ratio ladder and the window count.
# --scales, --pcts, --only and --graphs stay overridable so a cell can be
# narrowed or rerun, and --arrivals and --ratios pick a subset of what the
# figure declares. The four raw arrival flags are REFUSED alongside --figure,
# because overriding one of them produces a stream that is neither I1 nor I2
# and the figure would then be plotted from a third configuration its caption
# does not mention.
FIGURE=""

# Figure 3 is the mixed update/scan workload of PVLDB 18(3):599-612 section
# 5.2.5, run under both arrival models instead of their single one.
#
# WHY THE LADDER STOPS AT 10, AND THE BOUND IS I2'S AND NOT I1'S. At the 25%
# setting a window of W insertions is accompanied by 3W scans, and the draw is
# without replacement, so 3W cannot exceed the vertex count: past that the
# draw is cut to |V| and the row goes on reporting a ratio it is no longer
# running at.
#
# Under I1 the windows are even. With edge factor 16 and ten windows a window
# is 0.016p|V| edges at --pcts p, so 3W reaches |V| at p = 20.8 and 20 fits.
#
# Under I2 they are not. --stream_shape alternating with --stream_hot 3 makes
# a hot window (1 + 3) times a quiet one, so five hot and five quiet weight to
# 25 and a hot window takes 16% of the batch against a 10% mean, 1.6x. At
# --pcts 20 a hot window is 0.51|V| edges and asks for 1.54|V| scans, which is
# cut to |V| -- 1.95W instead of 3W, so those five windows silently run at
# about 34% updates. At --pcts 10 a hot window asks for 0.77|V| and fits.
#
# NOTE 2026-10-01: 20 removed for that reason. It was in the preset because
# the bound had been worked out for even windows only. ORIGINAL:
#   PCTS="0.1 1 10 20"
apply_figure() {
  case "$1" in
    3)
      SCALES="22 23 24 25 26 27"
      PCTS="0.1 1 10"
      WINDOWS=10
      ARRIVALS="I1 I2"
      # NOTE 2026-10-02: 0 prepended so the figure also runs the WHOLE-GRAPH
      # scan -- every vertex's full neighborhood -- which is the direct
      # realization of the paper's Scan primitive (one full forAllEdges pass),
      # and the contiguous-streaming case that is not penalised by the random
      # scatter a sampled ratio draws. r=0 means no --scan_ratio (the run_group
      # loop below already maps it to the whole-graph command line); its cells
      # carry no _r suffix. The 25/50/75 mixed-batch ladder is kept as the
      # random-query workload so both numbers are on the record. ORIGINAL:
      #   RATIOS="25 50 75"
      RATIOS="0 25 50 75"
      ;;
    *) echo "unknown figure: $1; this script serves Figure 3 only" >&2; exit 2 ;;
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

# GPU assignment, so the groups run side by side rather than in series. One
# group per device and never two processes on one device at once, because a
# baseline that shares a GPU competes for bandwidth with the one it is being
# compared against.
# NOTE 2026-10-03: baselines run in pairs, one after the other on a device,
# with LANCE and Hornet together; four devices instead of six. ORIGINAL:
#   declare -A GPU=( [GPMA]=0 [LPMA]=0 [CUSTINGER]=1 [GUNROCK]=2 [FAIMGRAPH]=3 [MOLT]=4 [HORNET]=5 )
#   GROUP0="GPMA LPMA"
#   GROUP1="CUSTINGER"
#   GROUP2="GUNROCK"
#   GROUP3="FAIMGRAPH"
#   GROUP4="MOLT"
#   GROUP5="HORNET"
declare -A GPU=( [MOLT]=0 [HORNET]=0 [GPMA]=1 [LPMA]=1 [CUSTINGER]=2 [GUNROCK]=2 [FAIMGRAPH]=3 )
GROUP0="MOLT HORNET"
GROUP1="GPMA LPMA"
GROUP2="CUSTINGER GUNROCK"
GROUP3="FAIMGRAPH"

# A COLD DEVICE MEASURES ITS OWN CLOCK RAMP. Every percentage is its own
# process, so without this the first window of each one pays CUDA context
# creation and a GPU still at idle clocks; the old logs show it as Hornet's
# first index at 8.0 ms against 0.9 ms for every window after. This is a small
# throwaway run on the target device, not part of any measurement.
# NOTE 2026-10-02: the warm-up now runs the baseline's OWN binary, not MOLT's
# for everyone. The old warm-up ran MOLT_SCAN_BENCH on the device regardless of
# which baseline was about to run, so it warmed the device clocks but not the
# other baseline's CUDA context, kernel load and first-touch; that baseline's
# first (smallest) cell still paid its own cold start, which showed up as an
# s22/0.1% outlier where a cold Hornet looked slower than LANCE. Warming each
# baseline with its own binary removes it. ORIGINAL ran ./MOLT_SCAN_BENCH here
# unconditionally with ${LANCE_FLAGS}.
warm_gpu() {
  local dev="$1"; local b="$2"
  local bin extra=""
  if [ "${b}" = "MOLT" ]; then bin="MOLT_SCAN_BENCH"; extra="${LANCE_FLAGS}"
  elif [ "${b}" = "GUNROCK" ]; then bin="${GUNROCK_BIN}"
  else bin="${b}_SCAN_BENCH"; fi
  docker exec -e CUDA_VISIBLE_DEVICES="${dev}" "${CONTAINER}" bash -lc "
    source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
    cd ${BUILD}
    export LD_PRELOAD=${BUILD}/libcugraph.so
    timeout 300 ./${bin} --rmat_scale 20 --rmat_edge_factor 16 \
      --pcts 0.1 --windows 2 ${extra}" > /dev/null 2>&1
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
    # NOTE 2026-10-03: --log_dir sends the logs elsewhere, e.g. logs/real-world.
    --log_dir) LOGS="$2"; shift 2 ;;
    --arrivals) ARRIVALS="$2"; shift 2 ;;
    --ratios)   RATIOS="$2"; shift 2 ;;
    # Consumed in the first pass above; accepted here so it is not an error.
    --figure)   FIGURE="$2"; shift 2 ;;
    --stream_hot)   STREAM_HOT="$2"; _saw_arrival_flag="$1"; shift 2 ;;
    --stream_order) STREAM_ORDER="$2"; _saw_arrival_flag="$1"; shift 2 ;;
    --stream_shape) STREAM_SHAPE="$2"; _saw_arrival_flag="$1"; shift 2 ;;
    --batch_gamma)  BATCH_GAMMA="$2"; _saw_arrival_flag="$1"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [ -n "${FIGURE}" ] && [ -n "${_saw_arrival_flag:-}" ]; then
  echo "${_saw_arrival_flag} cannot be combined with --figure: the arrival" >&2
  echo "model is part of what the figure IS, and overriding one of its four" >&2
  echo "flags gives a stream that is neither I1 nor I2. Use --arrivals to" >&2
  echo "pick one of the two, or drop --figure to drive the flags directly." >&2
  exit 2
fi

if [ -n "${VERIFY}" ] && [ -n "${RATIOS}" ]; then
  echo "--verify compares the whole adjacency against the input and a mixed" >&2
  echo "batch scans only the vertices the ratio asked for; run one or the other" >&2
  exit 2
fi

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
  # NOTE 2026-10-03: smallest file first, so the small graphs are on the record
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
# measures what is on disk; it does not decide when to compile. Building here
# is also not free, since a touched header under src/ invalidates libcugraph
# and the sweep then waits on a full library rebuild before its first
# measurement. Build the tree yourself with ./build.sh libcugraph, once, and
# run the sweeps against it. ORIGINAL:
#   docker exec -e CUDA_VISIBLE_DEVICES=0 "${CONTAINER}" bash -lc "
#     source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
#     cd ${BUILD}
#     cmake .. -GNinja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=ON > /dev/null
#     ninja -j32 MOLT_SCAN_BENCH HORNET_SCAN_BENCH CUSTINGER_SCAN_BENCH \
#                FAIMGRAPH_SCAN_BENCH GUNROCK_SCAN_BENCH GUNROCK_BIGPOOL_SCAN_BENCH \
#                GPMA_SCAN_BENCH LPMA_SCAN_BENCH" || exit 1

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
  # Warm each baseline that will actually run on this device, with its OWN
  # binary, before any measured cell. --only still filters by substring so it
  # can name a LIST and not just one baseline (the exact compare skipped every
  # group when --only named more than one, e.g. `--only "MOLT HORNET"`).
  for b in ${baselines}; do
    if [ -n "${ONLY}" ]; then
      case " ${ONLY} " in *" ${b} "*) ;; *) continue ;; esac
    fi
    warm_gpu "${dev}" "${b}"
  done
  # NOTE 2026-10-02: one 1 hr wall-clock budget per baseline. Each cell runs under
  # `timeout <remaining>`, and once a baseline's hour is gone its remaining cells
  # are skipped rather than started.
  local -A __deadline
  local __b
  for __b in ${baselines}; do __deadline[${__b}]=$(( $(date +%s) + CAP )); done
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
      # NOTE 2026-10-02: substring match so --only takes a LIST; the exact
      # compare skipped everything when --only named more than one baseline.
      # Same test as run_update.sh. ORIGINAL:
      #   [ -n "${ONLY}" ] && [ "${ONLY}" != "${b}" ] && continue
      if [ -n "${ONLY}" ]; then
        case " ${ONLY} " in *" ${b} "*) ;; *) continue ;; esac
      fi
      # RAW means the four stream flags as given, which is how this script
      # behaved before --figure; 0 means the scan is of the whole graph, which
      # is how it behaved before --ratios. Both keep the old command lines
      # byte-for-byte so the rows already in logs/ stay reproducible.
      for p in ${PCTS}; do
       for a in ${ARRIVALS:-RAW}; do
        for r in ${RATIOS:-0}; do
      local __rem=$(( ${__deadline[$b]} - $(date +%s) ))
      if [ ${__rem} -le 0 ]; then
        echo "${b} ${tag} p${p} ${a}/r${r} SKIPPED (1h total budget spent)"
        continue
      fi
      local af rf cell
      if [ "${a}" = "RAW" ]; then af="$(stream_args)"; else af="$(arrival_flags "${a}")"; fi
      if [ "${r}" = "0" ]; then rf=""; else rf="--scan_ratio ${r}"; fi
      cell="${b}_${tag}_p${p}"
      [ "${a}" != "RAW" ] && cell="${cell}_${a}"
      [ "${r}" != "0" ] && cell="${cell}_r${r}"
      local log="${LOGS}/figure${FIGURE:-x}_${cell}_${STAMP}.log"
      {
        echo "# $(date -Is) figure=${FIGURE:-none} baseline=${b} graph=${tag} pct=${p}" \
             "windows=${WINDOWS} arrival=${a} scan_ratio=${r} device=${dev} flags=\"${af}\""
      } > "${log}"
      if [ "${b}" = "MOLT" ]; then
        docker exec -e CUDA_VISIBLE_DEVICES="${dev}" "${CONTAINER}" bash -lc "
          source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
          cd ${BUILD}
          export LD_PRELOAD=${BUILD}/libcugraph.so
          timeout ${__rem} ./MOLT_SCAN_BENCH ${graph_args} \
            --pcts \"${p}\" --windows ${WINDOWS} ${af} ${rf} ${LANCE_FLAGS} ${VERIFY}" >> "${log}" 2>&1
      else
        local bin="${b}_SCAN_BENCH"
        [ "${b}" = "GUNROCK" ] && bin="${GUNROCK_BIN}"
        echo "# binary=${bin}" >> "${log}"
        docker exec -e CUDA_VISIBLE_DEVICES="${dev}" "${CONTAINER}" bash -lc "
          source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
          cd ${BUILD}
          timeout ${__rem} ./${bin} ${graph_args} \
            --pcts \"${p}\" --windows ${WINDOWS} ${af} ${rf} ${VERIFY}" >> "${log}" 2>&1
      fi
      echo "# exit=$? lines=$(grep -c '^SCAN' "${log}")" >> "${log}"
      echo "${b} ${tag} p${p} ${a}/r${r} done, $(grep -c '^SCAN' "${log}") SCAN lines"
        done
       done
      done
    done
  done
}

# NOTE 2026-10-02: --only spreads instead of serialising. The groups above
# are unchanged and still the default. A sweep narrowed to a subset used to
# inherit the grouping, so `--only "GPMA LPMA"` ran them one after the other
# on device 0 while five devices sat idle. A named subset now gets a device
# each, which keeps the only property that mattered: no two baselines on a
# device at once. ORIGINAL: the six lines below ran unconditionally.
if [ -n "${ONLY}" ]; then
  # NOTE 2026-10-02: ONLY_DEVICES lets the caller pin the --only spread to an
  # explicit, space-separated device list, so a subset can avoid GPUs that are
  # already busy with another run. Without it the spread keeps its old behaviour
  # of one device per baseline starting at 0. Example:
  #   ONLY_DEVICES="1 3" ./run_scan.sh --figure 3 --only "GPMA LPMA"
  _devs=(${ONLY_DEVICES:-})
  _d=0
  _i=0
  for _b in ${ONLY}; do
    if [ -z "${GPU[${_b}]+x}" ]; then
      echo "unknown baseline in --only: ${_b}" >&2
      exit 2
    fi
    if [ "${#_devs[@]}" -gt 0 ]; then dev="${_devs[$_i]}"; else dev="${_d}"; fi
    run_group "${dev}" "${_b}" &
    _d=$((_d + 1))
    _i=$((_i + 1))
  done
else
# NOTE 2026-10-03: four paired groups. ORIGINAL also ran:
#   run_group 4 ${GROUP4} &
#   run_group 5 ${GROUP5} &
run_group 0 ${GROUP0} &
run_group 1 ${GROUP1} &
run_group 2 ${GROUP2} &
run_group 3 ${GROUP3} &
fi
wait

# NOTE 2026-10-03: collect.py is not run from here. ORIGINAL:
# python3 "${HERE}/collect.py"
