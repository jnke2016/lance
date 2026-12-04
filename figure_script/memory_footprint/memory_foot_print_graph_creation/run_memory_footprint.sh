#!/usr/bin/env bash
#
# Memory footprint after graph creation: MOLT against six GPU dynamic graph
# baselines and a static cuGraph CSR reference.
#
# This is the script that produced results/results.tsv and results/table.md.
# It runs everything inside the project container and writes one log per
# sweep into logs/. See README.md for what the numbers mean and why the
# configuration is what it is.
#
#   ./run_memory_footprint.sh                 # the full sweep, s22..s27
#   ./run_memory_footprint.sh --scales "22 24"
#   ./run_memory_footprint.sh --graphs /path/to/real_world_dir
#   ./run_memory_footprint.sh --baselines "MOLT"
#
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---------------------------------------------------------------- environment
# The container is the only place any of this builds. It mounts the
# repository root at the identical path inside, so every path below is valid
# on both sides.
#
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
# NOTE 2026-10-02: one device for the whole serial sweep replaced by the same
# group map every other runner uses. The seven baselines are independent
# measurements, so running them one behind the other on a single device turned
# a sweep into a day. A group owns a device and its members run one after
# another, so no two baselines ever share a device and no footprint is
# measured against another process's allocations.
# ORIGINAL: DEVICE=6   # NVIDIA RTX PRO 6000 Blackwell, 97887 MiB
declare -A GPU=( [MOLT]=0 [HORNET]=0 [GPMA]=1 [LPMA]=1 [CUSTINGER]=2 \
                 [FAIMGRAPH]=2 [GUNROCK]=3 )
GROUP0="MOLT HORNET"
GROUP1="GPMA LPMA"
GROUP2="CUSTINGER FAIMGRAPH"
GROUP3="GUNROCK"
DEVICE=0
# Three levels up from figure_script/<experiment>/<dir> is the repository root.
BUILD="$(cd "${HERE}/../../.." && pwd)/dynamic_datastructure_baselines/LANCE/cpp/build"

SCALES="22 23 24 25 26 27"
EDGE_FACTOR=16
GRAPH_DIR=""
ONLY=""          # empty means every baseline, as in run_insertion.sh
# A cap, not a measurement. Anything slower than this is recorded as
# did-not-complete; see README.md on why 180 s is enough to separate the
# structures that work at a scale from the ones that do not.
CAP=180

# NOTE 2026-10-02: on top of the per-run cap above, each baseline gets a single
# 1 hr TOTAL wall-clock budget across its whole sweep. sweep_baseline sets a
# deadline; run_case clamps each run's timeout to the time left and skips once
# the hour is gone.
CAP_TOTAL=3600

while [ $# -gt 0 ]; do
  case "$1" in
    --scales)      SCALES="$2"; shift 2 ;;
    --edge_factor) EDGE_FACTOR="$2"; shift 2 ;;
    --graphs)      GRAPH_DIR="$2"; shift 2 ;;
    --device)      DEVICE="$2"; shift 2 ;;
    --cap)         CAP="$2"; shift 2 ;;
    # NOTE 2026-10-02: --only is the name every other runner uses, so it is
    # the name here too. --baselines still works, since it is in the logs of
    # every sweep run before today.
    # ORIGINAL: --baselines)   ONLY="$2"; shift 2 ;;
    --only|--baselines) ONLY="$2"; shift 2 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done

mkdir -p "${HERE}/logs" "${HERE}/results"
STAMP="$(date +%Y%m%d_%H%M%S)"
# NOTE 2026-10-02: one log per baseline rather than one per sweep, because
# baselines now run concurrently and four processes appending to one file
# cannot be read back. sweep_baseline sets this per call.
# ORIGINAL: LOG="${HERE}/logs/sweep_${STAMP}.log"
LOG=""

# ------------------------------------------------------------------- baselines
# Order is smallest to largest footprint, so a truncated run still reads
# sensibly. cuStinger is not attempted above s25 and Gunrock is run twice; see
# README.md, section "What each cell means".
BENCHES="MOLT HORNET CUSTINGER FAIMGRAPH GUNROCK GPMA LPMA"

# NOTE 2026-09-28: --baselines selects a subset, because partition, iceberg
# and sector are LANCE-only flags and a configuration change to LANCE leaves
# the other six footprints untouched. Rerunning them costs a CAP per Gunrock
# cell and buys nothing. Empty keeps the full list, so the default sweep is
# unchanged.
[ -n "${ONLY}" ] && BENCHES="${ONLY}"

# LANCE build flags, stated here rather than left to the benchmark's defaults.
# create_molt_graph_from_edgelist defaults inline_low_degree and sector to
# false; every LANCE measurement in this project uses them on, matching
# base_fixture.hpp, and inlining in particular changes the footprint because a
# low-degree vertex holds its neighbours in the descriptor instead of getting
# a unit allocated. The benchmark records these in its output line.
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
LANCE_FLAGS="--inline_low_degree 1 --partition 1 --iceberg 1 --sector 1"

# NOTE 2026-10-02: the build step removed, as in every other runner. A runner
# measures what is on disk; it does not decide when to compile. Build the tree
# yourself with ./build.sh libcugraph, once, and run the sweeps against it.
# ORIGINAL:
#   echo "=== building" | tee -a "${LOG}"
#   docker exec -e CUDA_VISIBLE_DEVICES="${DEVICE}" "${CONTAINER}" bash -lc "
#     source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
#     cd ${BUILD}
#     cmake .. -GNinja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=ON
#     ninja -j32 $(for b in ${BENCHES}; do printf '%s_FOOTPRINT_BENCH ' "$b"; done)
#   " >> "${LOG}" 2>&1
#   echo "build exit=$?" | tee -a "${LOG}"

# ----------------------------------------------------------------------- run
# LD_PRELOAD is not optional: the conda environment carries an unrelated
# libcugraph.so with the same soname, and without this the benchmarks bind to
# it instead of the one just built.
run_case() {
  local bench="$1"; shift
  local cap="${CAP}"
  # NOTE 2026-10-02: clamp to the baseline's remaining 1 hr total budget.
  if [ -n "${__deadline:-}" ]; then
    local __rem=$(( __deadline - $(date +%s) ))
    if [ ${__rem} -le 0 ]; then
      echo "rc_${bench}=budget" >> "${LOG}"
      return
    fi
    [ ${cap} -gt ${__rem} ] && cap=${__rem}
  fi
  docker exec -e CUDA_VISIBLE_DEVICES="${DEVICE}" "${CONTAINER}" bash -lc "
    source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
    cd ${BUILD}
    export LD_PRELOAD=\$PWD/libcugraph.so ${EXTRA_ENV:-}
    timeout ${cap} ./${bench}_FOOTPRINT_BENCH $*
  " >> "${LOG}" 2>&1
  echo "rc_${bench}=$?" >> "${LOG}"
}

# NOTE 2026-10-02: the sweep body wrapped in a function taking the baseline
# and its device, so that the four groups can run at once. The body itself is
# unchanged; the only edits are the two filters that skip every baseline but
# THIS, and the log name.
sweep_baseline() {
local THIS="$1"
DEVICE="$2"
LOG="${HERE}/logs/sweep_${THIS}_${STAMP}.log"
# NOTE 2026-10-02: one 1 hr total wall-clock budget for this baseline's sweep.
local __deadline=$(( $(date +%s) + CAP_TOTAL ))

{
  echo "# $(date -Is)  container=${CONTAINER}  env=${CONDA_ENV}  device=${DEVICE}  cap=${CAP}s"
  docker exec "${CONTAINER}" bash -lc "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader -i ${DEVICE}"
  docker exec "${CONTAINER}" bash -lc "source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV} && nvcc --version | tail -2"
} >> "${LOG}" 2>&1

for s in ${SCALES}; do
  for b in ${BENCHES}; do
    [ "${b}" = "${THIS}" ] || continue
    # cuStinger aborts at s26 and was not attempted above it; the cell is
    # untested rather than known to fail, and the README says so.
    if [ "${b}" = "CUSTINGER" ] && [ "${s}" -gt 25 ]; then continue; fi

    echo "----- ${b} s${s}" >> "${LOG}"
    if [ "${b}" = "GUNROCK" ]; then
      # Twice, because its default load factor of 0.7 stalls from s26 on:
      # its per-vertex tables draw overflow slabs from one shared 1 GiB
      # SlabAlloc pool and exhaust it. 0.4 gives 1.75x the buckets, which
      # completes, at 1.35x the memory. Both are reported.
      EXTRA_ENV="" run_case GUNROCK --rmat_scale "${s}" --rmat_edge_factor "${EDGE_FACTOR}"
      echo "----- ${b} s${s} load_factor=0.4" >> "${LOG}"
      EXTRA_ENV="GUNROCK_LOAD_FACTOR=0.4" run_case GUNROCK --rmat_scale "${s}" --rmat_edge_factor "${EDGE_FACTOR}"
    else
      EXTRA_ENV="" run_case "${b}" --rmat_scale "${s}" --rmat_edge_factor "${EDGE_FACTOR}" ${LANCE_FLAGS}
    fi
  done
done

# Real-world graphs need no preparation: the loader detects Matrix Market,
# SNAP edge lists, temporal edge lists and gzip from the content, not the
# extension. Drop files in a directory and point --graphs at it.
if [ -n "${GRAPH_DIR}" ]; then
  for f in "${GRAPH_DIR}"/*; do
    [ -f "${f}" ] || continue
    # NOTE 2026-10-03: it-* left out for now; it will be run later.
    case "$(basename "${f}")" in it-*) continue ;; esac
    for b in ${BENCHES}; do
      [ "${b}" = "${THIS}" ] || continue
      echo "----- ${b} $(basename "${f}")" >> "${LOG}"
      # NOTE 2026-09-28: LANCE_FLAGS added here. It was missing, so a
      # real-world graph was built with the benchmark's defaults, which have
      # partition and iceberg off, and its footprint would not have been
      # comparable to the rmat rows above.
      # EXTRA_ENV="" run_case "${b}" --file "${f}"
      EXTRA_ENV="" run_case "${b}" --file "${f}" ${LANCE_FLAGS}
    done
  done
fi

echo "SWEEPDONE" >> "${LOG}"
echo "log: ${LOG}"
}

# NOTE 2026-10-02: the launcher. With no --only the four groups run at once,
# one group per device, and a group's members run one behind the other. With
# --only the named baselines spread one per device instead of inheriting the
# grouping, so `--only "MOLT HORNET"` measures both at the same time rather
# than serialising them on device 0.
run_group() {
  local dev="$1"; shift
  for b in "$@"; do
    sweep_baseline "${b}" "${dev}"
    echo "${b} done on device ${dev}"
  done
}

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
echo "logs: ${HERE}/logs/sweep_*_${STAMP}.log"

# ------------------------------------------------------------------- collect
# NOTE 2026-09-28: was collect.py, deleted. It ordered logs by filename and
# resolved a tuning knob before supersession, so it reported September 25
# numbers for LANCE at s22, s24, s25 and s26 after today's sweep. See the
# docstring of make_tables.py.
# python3 "${HERE}/collect.py" "${HERE}"
python3 "${HERE}/make_tables.py" "${HERE}"
