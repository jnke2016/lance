#!/usr/bin/env bash
#
# Insertion cost and footprint growth: LANCE against six GPU dynamic graph
# systems.
#
# Protocol. Build the full base graph, then insert one batch of edges the
# structure does not already hold, sized at a fraction of the base edge count.
# Build and insertion are timed and measured separately; see
# LANCE/cpp/tests/benchmarks/insert_report.h for the output contract and for
# why the batch is new edges rather than a re-insertion.
#
#   ./run_insertion.sh                       # s22..s27, 0.1% .. 80%
#   ./run_insertion.sh --scales "22 25"
#   ./run_insertion.sh --pcts "1 10"
#   ./run_insertion.sh --figure 1            # Figure 1, both arrival models
#   ./run_insertion.sh --figure 1 --arrivals I2
#   ./run_insertion.sh --figure 1 --scales 22 --edge_factor 32
#   ./run_insertion.sh --figure 1 --graphs <datasets dir>
#
# A figure owns its arrival model and nothing else. --scales, --pcts,
# --edge_factor and --graphs stay overridable under --figure; the four arrival
# flags are refused with it, since the model is I1 or I2 and never a mix.
#
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# NOTE 2026-09-28: the container name and the build path were hard-coded and
# are now taken from the environment and from this script's own location. The
# name differs per machine, and the path was one specific checkout.
# CONTAINER=<one specific machine's container name>
# BUILD=/one/specific/checkout/IPDPS/dynamic_datastructure_baselines/LANCE/cpp/build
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
# A missing environment is not a soft failure. conda activate returns 0 for a
# name that does not exist, so cmake and nvcc then resolve to nothing, the
# build reports 127, and the benchmarks still run against whatever the bare
# container provides and emit rows that look valid. Check it up front.
if ! docker exec "${CONTAINER}" bash -lc \
     "source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}" 2>/dev/null; then
  echo "conda env '${CONDA_ENV}' not found in container '${CONTAINER}'." >&2
  echo "create it from environment/ipdps_cuda-129_arch-x86_64.yaml, or set" >&2
  echo "  export LANCE_CONDA_ENV=<your env>" >&2
  exit 2
fi
# NOTE 2026-10-02: every baseline ran serially on one pinned device. The same
# four groups the update study uses are adopted here instead, so a sweep is
# four-wide and no two baselines ever share a device at once. GUNROCK_BIGPOOL
# sits with GUNROCK because the two are the same binary at two pool sizes and
# must never be resident together. DEVICE is still the variable run_case
# reads; sweep_baseline assigns it per baseline inside its own subshell.
# ORIGINAL:
#   DEVICE=6
declare -A GPU=( [MOLT]=0 [HORNET]=0 [GPMA]=1 [LPMA]=1 [CUSTINGER]=2 \
                 [FAIMGRAPH]=2 [GUNROCK]=3 [GUNROCK_BIGPOOL]=3 )
GROUP0="MOLT HORNET"
GROUP1="GPMA LPMA"
GROUP2="CUSTINGER FAIMGRAPH"
GROUP3="GUNROCK GUNROCK_BIGPOOL"
DEVICE=0
# Three levels up from figure_script/<experiment>/<dir> is the repository
# root. The container mounts that root at the identical path, so an absolute
# path resolved here is valid inside as well.
BUILD="$(cd "${HERE}/../../.." && pwd)/dynamic_datastructure_baselines/LANCE/cpp/build"

SCALES="22 23 24 25 26 27"
PCTS="0.1 1 10 20 40 80"
EDGE_FACTOR=16
ONLY=""          # empty means every baseline the scale allows
# Real-world graphs, off unless --graphs points at a directory. Swept after
# the R-MAT ladder rather than interleaved with it, because the helpers that
# choose baselines, load factors and skips are all keyed on scale and a file
# has none.
GRAPH_DIR=""
# NOTE 2026-10-03: added, so a real-world sweep logs into its own directory
# instead of beside the R-MAT logs under the same names.
LOG_DIR="${HERE}/logs"

# Every cell is run REPEATS times and collect.py reports the MINIMUM
# insertion time of the group, with the relative standard deviation alongside
# so the spread stays visible.
#
# The minimum rather than the mean, and the reason is measured rather than
# conventional. Across the sweep of 2026-09-26 the variance tracks how short
# the measurement is, not which system is running: faimGraph, whose
# insertions take seconds, has a median relative standard deviation of 1%,
# while Hornet at tens of milliseconds has 58% and a worst spread of 24.3x.
# Every worst case lies between 60 and 455 ms. That is a fixed additive
# perturbation of order a hundred milliseconds landing on short runs, not an
# intrinsic property of any structure, and against additive contamination the
# minimum is the best estimate of the uncontaminated run. It is applied
# identically to all seven baselines.
#
# A repeat has to be a fresh process rather than a loop inside one, because
# insertion mutates the structure: a second insertion into an already-grown
# structure is not the same measurement as the first.
REPEATS=5

# Per-baseline repeat counts, for the two systems slow enough to be measured
# cleanly in one or two goes. Repeating them costs minutes and buys nothing:
# over five repeats faimGraph's relative standard deviation was 1% median and
# at most 2% on all but one cell, cuStinger's was 10% median. The systems
# that need repeating are the fast ones, where a fixed perturbation of a few
# hundred milliseconds dominates a short measurement.
REPEATS_FAIMGRAPH=1
REPEATS_CUSTINGER=2

# Per-run wall-clock cap. It is a cap and not a measurement: Gunrock spins
# rather than failing, because SlabAlloc's warp_allocate has no exhaustion
# exit, and faimGraph's insertion cost grows steeply with batch size.
#
# The cap is per run, not per cell: each of the REPEATS attempts gets CAP
# seconds. A cell that fails breaks out of the repeat loop immediately, so a
# failing cell costs one CAP rather than REPEATS of them.
CAP=120

# faimGraph gets a larger cap, and is the only baseline that needs one. It
# was the sole source of timeouts in the sweep of 2026-09-26, where every
# other system's slowest single run sat well inside CAP: cuStinger 43.8s,
# Hornet 5.9s, LPMA 4.3s, LANCE 1.9s, GPMA 0.9s.
#
# Its cost grows steeply with batch size even on the lock-free
# VERTEXCENTRICSORTED path: 6.5s for a 10% batch at scale 22, 78.7s for 80%,
# 116.5s for 20% at scale 24. On that trend the three cells that timed out
# need roughly 200s (s23 80%), 250s (s24 40%) and 550s (s24 80%), so 600s
# captures them. It does not rescue scale 25 and above, where a single cell
# runs into the tens of minutes.
CAP_FAIMGRAPH=600

# NOTE 2026-10-02: on top of the per-run caps above, each baseline gets a single
# 1 hr TOTAL wall-clock budget across its whole sweep. sweep_baseline sets a
# deadline; run_case clamps each run's timeout to the time left and skips once
# the hour is gone. The per-run caps still bound any single attempt.
CAP_TOTAL=3600

# LANCE build flags, stated here rather than left to the benchmark's defaults;
# see the memory-footprint runner for why. Recorded in the output line.
#
# --rmm_pool is always on. Without it LANCE calls cudaMalloc inside the timed
# region and the timing measures the driver as much as the insertion:
# measured at scale 23 with an 80% batch, 95.0 ms unpooled against 36.1 ms
# pooled, so roughly 60% of the unpooled figure was allocator cost. Gunrock
# and faimGraph both take their memory from a pool reserved at construction,
# so timing LANCE against the driver was not a like-for-like comparison.
#
# It does not touch the memory columns. With --rmm_pool the benchmark reads
# its marks from an RMM statistics adaptor rather than cudaMemGetInfo, which
# reports what the structure asked for and never the pool behind it: the same
# cell gives 552.002 MiB pooled against 554.000 MiB unpooled, the difference
# being allocation granularity. The pool is process-wide infrastructure that
# LANCE does not own, unlike Gunrock's slab pool and faimGraph's arena, which
# their structures allocate, own and free, and which are therefore counted
# against them.
# Partition and iceberg are ON, and the reason is measured. At scale 22 with a
# 10% insertion batch, the three configurations give:
#
#   partition iceberg   memory added   B/edge   fill   insert
#       0        0        68.0 MiB     6.746   0.711    7.9 ms
#       1        0        59.4 MiB     6.410   0.763   16.1 ms
#       1        1        47.4 MiB     6.231   0.790   16.7 ms
#
# With partition off, molt_shape gives every multi-leaf vertex a tree of
# leaves and internal nodes. With it on, those vertices are hashed instead:
# molt_shape only partitions the multi-leaf case, which is degree above
# max_slots = 32, because a height-1 vertex has no index to remove and
# hashing it would buy nothing.
#
# iceberg is meaningless without partition. It selects molt_level_slack,
# 1 instead of 2, which halves the provisioning of each new level, and
# molt_level_slack is reached only from molt_level_buckets, whose only
# caller is the partitioned insert path. Toggling iceberg with partition off
# produces byte-identical output, which is how this was found.
#
# The cost is insertion time, roughly 2x, and almost all of it comes from
# partition rather than iceberg.
LANCE_FLAGS="--inline_low_degree 1 --partition 1 --iceberg 1 --sector 1 --deep_levels 1 --rmm_pool"

# STREAMING. At 0 every cell inserts its batch in one call, which is the
# one-shot protocol and what INSERT lines report. Above 0 the batch is cut
# into that many time windows and inserted one window at a time into the same
# structure, and the benchmarks emit STREAM lines instead, one per window.
#
# This is the protocol the survey uses in its Figure 3(b): edges carry
# timestamps, the time range is split into equal intervals, and the edges in
# one interval form a batch. It is the only protocol that exercises repeated
# growth, where reserved space runs out and blocks are reallocated and copied
# again and again. STREAM_HOT bends the timestamp distribution; 0 gives
# near-equal windows, higher values give hot and quiet periods.
#
# STREAM_ORDER says WHOSE edges land together, which STREAM_HOT does not
# touch. "uniform" gives every edge its own independent timestamp, so a
# window is a uniformly random subset of the batch and consecutive edges
# share almost no endpoints. "bursty" wakes a VERTEX at a random time and
# lets it deliver its edges then, so an edge arrives when its earlier
# endpoint wakes and a hub hands over its whole neighbourhood inside one
# window. The second is the shape a real feed has and the first is the shape
# every one of these systems has been measured on.
#
# Neither knob is visible in a time, so every STREAM row carries its own
# window: window_pct with period=hot|quiet for STREAM_HOT, and
# edges_per_src with top_src_share for STREAM_ORDER, the latter sitting just
# above 1 under uniform and rising with hub degree under bursty. The columns
# are emitted for both orders, so the two runs are compared on the same
# evidence instead of on the flag that was passed.
STREAM_WINDOWS=0
STREAM_HOT=0
STREAM_ORDER=uniform

# NOTE 2026-10-01: added. --stream_shape was parsed by the benches and
# measured on every STREAM row, but this script never passed it, so a run
# asking for the alternating hot/quiet cycle silently got the monotone decay
# instead and I2 was unreachable from here. run_scan.sh already had it.
#
# WHAT THE SHAPE IS, as opposed to how deep the hot periods are. STREAM_HOT
# sets the amplitude; this sets whether the hot windows alternate with quiet
# ones or whether one large window is followed by monotone decay. monotone is
# the original behaviour and stays the default, so a sweep that does not ask
# for it reproduces what is already in results/.
STREAM_SHAPE=monotone

# WHICH EDGES ARE IN THE BATCH AT ALL, which neither knob above touches.
# Both batch draws give a vertex new edges in proportion to the edges it
# already holds, and a real burst is not spread over the whole degree
# distribution: a few vertices take almost all of it. BATCH_GAMMA leans the
# selection on hubs by weighting it with base out-degree to the power
# gamma - 1, so 1 is the draw every measurement so far used and higher
# concentrates the batch. Continuous, with no jump at 1, and it applies to
# R-MAT and to the real-world files alike. See the README.
#
# The concentrated case for this paper is 1.5, which puts 79% of the batch on
# the top 1% of vertices against 47% at 1. Left at 1 by default so a plain
# sweep still reproduces what is already in results/.
BATCH_GAMMA=1

# NOTE 2026-10-01: added. A figure in the paper is a named set of cells, and
# writing those cells out by hand every time is how a figure ends up plotted
# from flags that are not the ones its caption claims. --figure names the set
# instead, so `--figure 1` IS Figure 1 and a log records which figure it
# belongs to. See z_tmp for the figure list.
#
# THE TWO ARRIVAL MODELS, and there is no third. A figure that grows a
# structure uses one or both, and each is four flags that only make sense
# together, so they are named once here rather than repeated per figure.
FIGURE=""
ARRIVALS=""   # empty means "use whatever the individual stream flags say"

apply_arrival() {
  case "$1" in
    I1) STREAM_ORDER=uniform; STREAM_SHAPE=monotone;    STREAM_HOT=0; BATCH_GAMMA=1 ;;
    I2) STREAM_ORDER=bursty;  STREAM_SHAPE=alternating; STREAM_HOT=3; BATCH_GAMMA=1.5 ;;
    *)  echo "unknown arrival model: $1" >&2; exit 2 ;;
  esac
}

# Figure 1 is insertion alone under both arrival models: the base is built,
# the batch arrives in ten windows, and nothing is removed or queried.
apply_figure() {
  case "$1" in
    1)
      SCALES="22 23 24 25 26 27"
      PCTS="0.1 1 10 20 40 80"
      STREAM_WINDOWS=10
      ARRIVALS="I1 I2"
      ;;
    *) echo "unknown figure: $1; this script serves Figure 1 only" >&2; exit 2 ;;
  esac
}

# A FIRST PASS, so that a flag written after --figure still overrides the
# preset. --scales, --pcts, --edge_factor and --graphs are what anyone narrows
# or redirects, and a preset that clobbered them would make the narrowing
# silently ineffective.
#
# WHAT A NAMED MODEL OWNS AND WHAT IT DOES NOT. The four arrival flags ARE the
# arrival model, and I1 and I2 are the only two there are. Overriding one of
# them alongside --figure or --arrivals would produce a third configuration,
# so it is refused rather than resolved: the loop at the bottom writes the
# model's values after parsing, which would have made the override silently
# ineffective. Which graph the model runs on is a different question and stays
# open. The refusal itself is below the parse loop; this pass only records
# that one of the four was written on the command line at all.
for _i in $(seq 1 $#); do
  case "$(eval echo "\${$_i}")" in
    --figure)
      _j=$((_i + 1))
      FIGURE="$(eval echo "\${$_j}")"
      apply_figure "${FIGURE}"
      ;;
    --stream_order|--stream_shape|--stream_hot|--batch_gamma)
      _saw_arrival_flag="$(eval echo "\${$_i}")"
      ;;
  esac
done
while [ $# -gt 0 ]; do
  case "$1" in
    --scales) SCALES="$2"; shift 2 ;;
    --pcts)   PCTS="$2"; shift 2 ;;
    # NOTE 2026-10-01: added. The edge factor was a fixed 16 with no way to
    # pass it, so a figure could be narrowed by scale but not by density.
    --edge_factor) EDGE_FACTOR="$2"; shift 2 ;;
    --graphs) GRAPH_DIR="$2"; shift 2 ;;
    --log_dir) LOG_DIR="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --cap)    CAP="$2"; shift 2 ;;
    --cap_faimgraph) CAP_FAIMGRAPH="$2"; shift 2 ;;
    # Restrict the sweep to a subset of baselines, so a single system can be
    # re-measured without disturbing cells that are already correct.
    # collect.py keys on (baseline, scale, percentage) and a later log wins,
    # so a partial rerun supersedes rather than duplicates.
    # NOTE 2026-10-02: --only is the name every other runner uses, so it is
    # the name here too. --baselines still works, since it is what the logs
    # and the notes in this file were written against.
    # ORIGINAL: --baselines) ONLY="$2"; shift 2 ;;
    --only|--baselines) ONLY="$2"; shift 2 ;;
    --repeats)            REPEATS="$2"; shift 2 ;;
    --stream_windows)     STREAM_WINDOWS="$2"; shift 2 ;;
    --stream_hot)         STREAM_HOT="$2"; shift 2 ;;
    --stream_order)       STREAM_ORDER="$2"; shift 2 ;;
    --stream_shape)       STREAM_SHAPE="$2"; shift 2 ;;
    # Consumed in the first pass above; accepted here so it is not an error.
    --figure)             FIGURE="$2"; shift 2 ;;
    # Overrides the figure's own list, so one cell of a figure can be rerun.
    --arrivals)           ARRIVALS="$2"; shift 2 ;;
    --batch_gamma)        BATCH_GAMMA="$2"; shift 2 ;;
    --repeats_faimgraph)  REPEATS_FAIMGRAPH="$2"; shift 2 ;;
    --repeats_custinger)  REPEATS_CUSTINGER="$2"; shift 2 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done

# THE GUARD KEYS ON ARRIVALS AND NOT ON FIGURE, because ARRIVALS is what makes
# a named model own the four flags: apply_arrival writes their values at the
# bottom of this script for every entry in the list, whether the list came
# from --figure or straight from --arrivals. Keyed on FIGURE it let
# `--arrivals I2 --batch_gamma 2` through and then discarded the 2.
# It has to sit after the parse loop, since --arrivals is read there, while
# the detection above has to sit before it, since a flag that was passed and
# a flag that was defaulted are indistinguishable afterwards.
if [ -n "${ARRIVALS}" ] && [ -n "${_saw_arrival_flag:-}" ]; then
  echo "${_saw_arrival_flag} cannot be combined with a named arrival model:" >&2
  echo "the model is I1 or I2 and not a mix of the two. Drop ${_saw_arrival_flag}," >&2
  echo "or drop --figure and --arrivals and set all four flags yourself." >&2
  exit 2
fi

# WHICH BASELINE RUNS AT WHICH SCALE, and why the list is not uniform.
#
# A system that cannot build a graph cannot be asked to insert into one, so
# the matrix below is exactly the set of cells that completed in the
# memory-footprint experiment. cuStinger, GPMA, and LPMA exhaust device memory
# beyond scale 25; Gunrock does so at scale 27. Running them anyway would
# spend the cap on a failure already recorded there.
#
# Gunrock additionally needs its load factor lowered from the default 0.70 at
# scale 26, where its per-vertex tables otherwise exhaust the slab pool they
# share. See the footprint experiment's README.
#
# NOTE 2026-10-01: the small-scale arm added. The list shrinks as the scale
# RISES, because the reason a baseline is dropped is that it ran out of
# memory, so the catch-all was written for 27 and above. A scale BELOW the
# ladder fell into that same catch-all and silently got the three-baseline
# list, when a small graph is the one case where all seven certainly fit.
# ORIGINAL:
#   22|23|24|25) echo "MOLT HORNET CUSTINGER FAIMGRAPH GUNROCK GPMA LPMA" ;;
#   26)          echo "MOLT HORNET FAIMGRAPH GUNROCK" ;;
#   *)           echo "MOLT HORNET FAIMGRAPH" ;;
baselines_for_scale() {
  case "$1" in
    26)          echo "MOLT HORNET FAIMGRAPH GUNROCK" ;;
    *)
      if [ "$1" -le 25 ]; then
        echo "MOLT HORNET CUSTINGER FAIMGRAPH GUNROCK GPMA LPMA"
      else
        echo "MOLT HORNET FAIMGRAPH"
      fi
      ;;
  esac
}

# GUNROCK_BIGPOOL is the same binary built with a 2 GiB slab pool instead of
# the shipped 1 GiB, and it runs exactly the cells plain GUNROCK cannot: the
# complement of the GUNROCK entries in skip_cell. The two never measure the
# same cell, so they do not compete in collect.py.
#
# It is a separate binary because the pool size is a compile-time template
# argument in SlabHash, not a runtime knob like GUNROCK_LOAD_FACTOR, and a
# separate set of cells because the pool is allocated eagerly: giving every
# Gunrock cell the larger pool would add its full size to Gunrock's build
# footprint even where the shipped pool was sufficient.
gunrock_bigpool_cell() {
  case "$1 $2" in
    "23 80"|"24 40"|"24 80") return 0 ;;
    "25 10"|"25 20"|"25 40"|"25 80") return 0 ;;
    "26 10"|"26 20"|"26 40"|"26 80") return 0 ;;
  esac
  return 1
}

gunrock_load_factor_for_scale() {
  [ "$1" -ge 26 ] && echo "0.50" || echo "0.70"
}

# WHICH INDIVIDUAL CELLS ARE SKIPPED, and why.
#
# Building a graph at a scale does not imply absorbing every batch size at
# that scale, so a few cells are excluded per fraction rather than per scale.
# Each one below was measured to fail in the sweep of 2026-09-26 and the
# failure is a property of the baseline, not of the harness. They are listed
# rather than silently dropped so the table can report them as results.
#
#   Gunrock   Its slab pool is one eager cudaMalloc fixed at compile time:
#             log_num_mem_blocks = 8 and num_super_blocks = 32 in SlabHash's
#             slab_hash_global.cuh, giving 1.00 GiB, about 8.4M slabs or 126M
#             overflow edges. There is no resize path. Worse, the allocator
#             does not report exhaustion: warp_allocate in slab_alloc.cuh
#             loops on `if (free_lane == 0) { updateMemBlockIndex(...);
#             continue; }` with no exit, so a full pool spins until the cap
#             instead of failing. num_super_blocks cannot be raised, the slab
#             address gives the super block index only 5 bits. Enlarging
#             log_num_mem_blocks would work but adds its whole increase to
#             Gunrock's build footprint, which would invalidate the
#             memory-footprint table, so the limitation is reported instead.
#
#   Hornet    Genuine device exhaustion, confirmed after its 32-bit byte
#             count was widened: "out of memory cudaMalloc" inside
#             SoAData.i.cuh at s26 80% and s27 40%, thrust bad_alloc at
#             s27 80%, on a 97 GB card. Hornet adds 36,636 MiB to absorb a
#             40% batch at s26, so twice that does not fit beside the graph.
#
# Hornet at s25 80% and cuStinger at s23 80%, s24 40/80% and s25 20/40/80%
# also failed in that sweep, but those were 32-bit overflows inside the
# baselines. They have since been patched and all seven cells now produce
# numbers, so they are deliberately absent from the list below.
skip_cell() {
  local b="$1" s="$2" p="$3"
  # Nothing is skipped in streaming mode. Every entry below was measured on
  # the one-shot protocol, where the whole batch lands in a single call, and
  # that is not what streaming asks of a structure. Hornet is the clear case:
  # it exhausts the device inserting 841M edges at once at s26 80%, but in
  # ten windows it sees 84M at a time, and at 40% it added only 9,682 MiB
  # streamed against 36,604 MiB one-shot. Carrying the one-shot exclusions
  # into streaming reports a limitation the protocol does not actually hit.
  [ "${STREAM_WINDOWS}" -gt 0 ] && return 1
  case "${b} ${s} ${p}" in
    "GUNROCK 23 80")                                 return 0 ;;
    "GUNROCK 24 40"|"GUNROCK 24 80")                 return 0 ;;
    "GUNROCK 25 10"|"GUNROCK 25 20"|"GUNROCK 25 40"|"GUNROCK 25 80") return 0 ;;
    "GUNROCK 26 10"|"GUNROCK 26 20"|"GUNROCK 26 40"|"GUNROCK 26 80") return 0 ;;
    "HORNET 26 80"|"HORNET 27 40"|"HORNET 27 80")    return 0 ;;
  esac
  return 1
}

mkdir -p "${LOG_DIR}" "${HERE}/results" "${HERE}/figures"
STAMP="$(date +%Y%m%d_%H%M%S)"

# NOTE 2026-10-01: the log name and its header moved below, into the arrival
# loop, so each arrival model writes its own file. Two models in one log would
# put two different cells under the same `----- BASELINE sNN pct=P` marker and
# nothing downstream could tell them apart. ORIGINAL:
#   LOG="${HERE}/logs/sweep_$(date +%Y%m%d_%H%M%S).log"
#   { echo "# $(date -Is) container=... stream_order=${STREAM_ORDER} ..."
#     docker exec "${CONTAINER}" bash -lc \
#       "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader -i ${DEVICE}"
#   } >> "${LOG}" 2>&1

run_case() {
  local bench="$1"; shift
  local cap="${CAP}"
  [ "${bench}" = "FAIMGRAPH" ] && cap="${CAP_FAIMGRAPH}"
  # NOTE 2026-10-02: clamp to the baseline's remaining 1 hr total budget.
  if [ -n "${__deadline:-}" ]; then
    local __rem=$(( __deadline - $(date +%s) ))
    if [ ${__rem} -le 0 ]; then
      echo "rc_${bench}=budget" >> "${LOG}"
      return
    fi
    [ ${cap} -gt ${__rem} ] && cap=${__rem}
  fi
  local stream=""
  # NOTE 2026-10-01: --stream_shape appended. ORIGINAL:
  #   stream="--stream_windows ${STREAM_WINDOWS} --stream_hot ${STREAM_HOT} --stream_order ${STREAM_ORDER}"
  [ "${STREAM_WINDOWS}" -gt 0 ] && \
    stream="--stream_windows ${STREAM_WINDOWS} --stream_hot ${STREAM_HOT} --stream_order ${STREAM_ORDER} --stream_shape ${STREAM_SHAPE}"
  # NOTE 2026-10-04: GUNROCK runs the 8 GiB slab-pool binary
  # (SLABHASH_LOG_NUM_MEM_BLOCKS=11, see LANCE/cpp/CMakeLists.txt) on the
  # gunrock_bigpool_cell cells only, where the shipped 1 GiB pool spins once
  # exhausted; the caller sets GR_BIG=1 for those. The log keeps the GUNROCK
  # name. ORIGINAL, in the docker exec below:
  #   timeout ${cap} ./${bench}_INSERTION_BENCH $* --batch_gamma ${BATCH_GAMMA} ${stream}
  local bin="${bench}"
  [ "${bench}" = "GUNROCK" ] && [ "${GR_BIG:-0}" = "1" ] && bin="GUNROCK_BIGPOOL"
  docker exec -e CUDA_VISIBLE_DEVICES="${DEVICE}" "${CONTAINER}" bash -lc "
    source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
    cd ${BUILD}
    export LD_PRELOAD=\$PWD/libcugraph.so ${EXTRA_ENV:-}
    timeout ${cap} ./${bin}_INSERTION_BENCH $* --batch_gamma ${BATCH_GAMMA} ${stream}
  " >> "${LOG}" 2>&1
  echo "rc_${bench}=$?" >> "${LOG}"
}

# NOTE 2026-10-01: the R-MAT ladder and the real-world pass are now the body
# of this function rather than top-level code, so the arrival loop at the
# bottom can run them once per model. Nothing inside is changed.
#
# NOTE 2026-10-02: it now runs ONE baseline, into ITS OWN log, on ITS OWN
# device, because baselines run in parallel and appending them all to one file
# would interleave the `----- baseline ...` blocks into nonsense. The loops
# below are otherwise untouched: the per-baseline filter replaces the --only
# filter, since the launcher already honours --only when it builds its list.
# ORIGINAL: sweep_one() took no arguments and wrote to the shared ${LOG}.
sweep_baseline() {
local THIS="$1"
DEVICE="$2"
local tag="$3"
# NOTE 2026-10-03: ${LOG_DIR}. ORIGINAL:
#   LOG="${HERE}/logs/sweep_${tag}${THIS}_${STAMP}.log"
LOG="${LOG_DIR}/sweep_${tag}${THIS}_${STAMP}.log"
# NOTE 2026-10-02: one 1 hr TOTAL wall-clock budget per baseline, spanning BOTH
# arrival models. The arrival loop at the bottom calls this function once per
# model (I1, then I2), so a per-call local would give each model its own hour
# (2 h per baseline). The deadline is therefore persisted in a per-baseline file
# keyed by this run's STAMP: the first model creates it, the second reads the
# same value, so I1+I2 together share the one hour.
# NOTE 2026-10-03: ${LOG_DIR}. ORIGINAL:
#   local __dlf="${HERE}/logs/.deadline_${THIS}_${STAMP}"
local __dlf="${LOG_DIR}/.deadline_${THIS}_${STAMP}"
local __deadline
if [ -s "${__dlf}" ]; then
  __deadline=$(cat "${__dlf}")
else
  __deadline=$(( $(date +%s) + CAP_TOTAL ))
  echo "${__deadline}" > "${__dlf}"
fi

{
  echo "# $(date -Is)  container=${CONTAINER}  env=${CONDA_ENV}  device=${DEVICE}  cap=${CAP}s/${CAP_FAIMGRAPH}s(fg)  repeats=${REPEATS}/${REPEATS_CUSTINGER}(cust)/${REPEATS_FAIMGRAPH}(fg)  figure=${FIGURE:-none} arrival=${ARRIVAL:-none}  stream_windows=${STREAM_WINDOWS} stream_hot=${STREAM_HOT} stream_order=${STREAM_ORDER} stream_shape=${STREAM_SHAPE} batch_gamma=${BATCH_GAMMA}  baselines=${THIS}"
  docker exec "${CONTAINER}" bash -lc \
    "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader -i ${DEVICE}"
} >> "${LOG}" 2>&1

for s in ${SCALES}; do
  lf="$(gunrock_load_factor_for_scale "${s}")"
  for b in $(baselines_for_scale "${s}") GUNROCK_BIGPOOL; do
    # NOTE 2026-10-02: one baseline per call now; the launcher applied --only.
    # ORIGINAL:
    #   if [ -n "${ONLY}" ] && ! echo " ${ONLY} " | grep -q " ${b} "; then continue; fi
    [ "${b}" = "${THIS}" ] || continue
    # GUNROCK_BIGPOOL is opt-in: it never joins a sweep that did not name it.
    if [ "${b}" = "GUNROCK_BIGPOOL" ] && [ -z "${ONLY}" ]; then continue; fi
    for p in ${PCTS}; do
      if [ "${b}" = "GUNROCK_BIGPOOL" ]; then
        gunrock_bigpool_cell "${s}" "${p}" || continue
      elif skip_cell "${b}" "${s}" "${p}"; then
        echo "----- ${b} s${s} pct=${p} rep=1" >> "${LOG}"
        echo "rc_${b}=skipped" >> "${LOG}"
        continue
      fi
      reps="${REPEATS}"
      [ "${b}" = "FAIMGRAPH" ]  && reps="${REPEATS_FAIMGRAPH}"
      [ "${b}" = "CUSTINGER" ]  && reps="${REPEATS_CUSTINGER}"
      for rep in $(seq 1 "${reps}"); do
        echo "----- ${b} s${s} pct=${p} rep=${rep}" >> "${LOG}"
        if [ "${b}" = "GUNROCK" ] || [ "${b}" = "GUNROCK_BIGPOOL" ]; then
          # NOTE 2026-10-04: GR_BIG added, see run_case. ORIGINAL:
          #   EXTRA_ENV="GUNROCK_LOAD_FACTOR=${lf}" run_case "${b}" \
          _big=0; gunrock_bigpool_cell "${s}" "${p}" && _big=1
          GR_BIG="${_big}" EXTRA_ENV="GUNROCK_LOAD_FACTOR=${lf}" run_case "${b}" \
            --rmat_scale "${s}" --rmat_edge_factor "${EDGE_FACTOR}" --pct "${p}"
        else
          EXTRA_ENV="" run_case "${b}" \
            --rmat_scale "${s}" --rmat_edge_factor "${EDGE_FACTOR}" --pct "${p}" ${LANCE_FLAGS}
        fi
        # A cell that fails once fails every time; do not spend the cap twice.
        [ "$(tail -1 "${LOG}")" = "rc_${b}=0" ] || break
      done
    done
  done
done

# --------------------------------------------------------------- real world
# THE BATCH IS GENERATED, NOT CARVED OUT OF THE FILE, so the base is the whole
# dataset and a row labelled with a graph is measured on that graph.
#
# R-MAT above gets its batch from a second generator stream, seed 1 against the
# base's seed 0, so the batch carries the base's degree skew. A real-world file
# has no such stream, so graph_source draws both endpoints in proportion to
# degree, which reproduces that same property: a vertex gains new edges in
# proportion to the edges it already holds, so hubs are hit and the growth
# paths this study measures actually fire. Nothing is passed for it; the
# benchmark selects the draw from whether --file was given. See graph_source.h.
#
# The baseline list is the one the s22-25 rung uses, and Gunrock runs at its
# default load factor: both of the helpers above key on scale, which a file
# does not have, so a real-world cell that stalls or exhausts is recorded by
# the cap rather than predicted by a skip rule.
if [ -n "${GRAPH_DIR}" ]; then
  # NOTE 2026-10-03: smallest file first, as the R-MAT ladder runs smallest
  # scale first; the glob ran them alphabetically. ORIGINAL:
  #   for f in "${GRAPH_DIR}"/*; do
  for f in $(ls -Sr "${GRAPH_DIR}"/*); do
    [ -f "${f}" ] || continue
    # NOTE 2026-10-03: it-* left out for now; it will be run later.
    case "$(basename "${f}")" in it-*) continue ;; esac
    g="$(basename "${f}")"
    for b in MOLT HORNET CUSTINGER FAIMGRAPH GUNROCK GPMA LPMA; do
      # NOTE 2026-10-02: see the R-MAT loop above. ORIGINAL:
      #   if [ -n "${ONLY}" ] && ! echo " ${ONLY} " | grep -q " ${b} "; then continue; fi
      [ "${b}" = "${THIS}" ] || continue
      for p in ${PCTS}; do
        reps="${REPEATS}"
        [ "${b}" = "FAIMGRAPH" ]  && reps="${REPEATS_FAIMGRAPH}"
        [ "${b}" = "CUSTINGER" ]  && reps="${REPEATS_CUSTINGER}"
        for rep in $(seq 1 "${reps}"); do
          echo "----- ${b} ${g} pct=${p} rep=${rep}" >> "${LOG}"
          if [ "${b}" = "GUNROCK" ]; then
            EXTRA_ENV="" run_case "${b}" --file "${f}" --pct "${p}"
          else
            EXTRA_ENV="" run_case "${b}" --file "${f}" --pct "${p}" ${LANCE_FLAGS}
          fi
          [ "$(tail -1 "${LOG}")" = "rc_${b}=0" ] || break
        done
      done
    done
  done
fi

echo "SWEEPDONE" >> "${LOG}"
}   # sweep_baseline

# A group is a device: its baselines run one after the other on it, never
# together, so a row is never measured on a device that is serving someone
# else. Groups run in parallel.
run_group() {
  local dev="$1"; shift
  for b in "$@"; do
    sweep_baseline "${b}" "${dev}" "${_tag}"
    echo "${b} done on device ${dev}"
  done
}

# ONE SWEEP PER ARRIVAL MODEL, and the models run one after the other rather
# than together: each wants all four device groups. With no --figure and no
# --arrivals the list is a single unnamed entry, which runs exactly once with
# whatever the stream flags say.
#
# NOTE 2026-10-02: --only spreads instead of serialising. The four groups pair
# baselines so a FULL sweep fits on four devices, and that is unchanged and
# still the default. A sweep narrowed to a subset used to inherit the pairing,
# so `--only "MOLT HORNET"` ran two baselines one after the other on one
# device while the rest sat idle. A named subset now gets a device each.
for _arr in ${ARRIVALS:-_}; do
  if [ "${_arr}" = "_" ]; then
    ARRIVAL=""
    _tag=""
  else
    apply_arrival "${_arr}"
    ARRIVAL="${_arr}"
    _tag="figure${FIGURE:-x}_${_arr}_"
  fi

  if [ -n "${ONLY}" ]; then
    _d="${DEVICE:-0}"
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
done
echo "logs: ${LOG_DIR}/sweep_*${STAMP}.log"
