#!/usr/bin/env bash
#
# ROW-SLOT (growth-row width) ablation for LANCE.
#
# molt_row_slots is a COMPILE-TIME constant in
#   dynamic_datastructure_baselines/LANCE/cpp/include/cugraph/molt_graph.hpp
# A growth row holds `molt_row_slots` entries, the last of which is a
# continuation pointer, so a row names molt_row_slots-1 levels directly and a
# vertex with L levels needs ceil(L / (molt_row_slots-1)) rows. This study
# sweeps it:
#   4  default : 3 levels/row, one pointer chase every 3 levels (Overleaf/paper)
#   8  wide    : 7 levels/row, every measured depth fits in a single row
#   2  narrow  : 1 level/row,  a pointer chase at EVERY level
#
# Because the value is compile-time, each setting needs its own binary. --build
# rewrites the constant, rebuilds MOLT_SCAN_BENCH + MOLT_LOOKUP_BENCH, and
# snapshots them as MOLT_{SCAN,LOOKUP}_BENCH_i32_s<N> (then restores the header
# to the default 4). Without --build the snapshot for <N> must already exist.
#
# THE EXPERIMENT IS THE PAPER'S, restricted to one pct per op and two datasets:
#   scan   = Figure 3 cell : --pcts 10, --windows 10, whole-graph (r=0), I2 burst
#   lookup = Figure 4 cell : --pcts 50, --windows 50, --lookup_history slide,
#            --lookup_from base, --lookup_mix mixed, draws {edge,vertex},
#            --lookup_mode all (thread/warp/level), I2 burst, 2^20 queries
# Both append --profile (gated, outside the timed region) so each run also emits
# a PROFILE line: the decoded level histogram, growth bytes and total memory.
#
# DATASETS: synthetic R-MAT scale 25 (edge factor 16) and real-world
# soc-twitter-2010. Scale 26/27 and it-2004 exceed INT32_MAX edges once the
# lookup slide churns them (the benches are vertex_t=edge_t=int32) and OOM;
# europe_osm is single-level and uninformative for a growth-row study.
#
# USAGE
#   ./run_row_slots_ablation.sh --slots 2 --build        # build + run slots=2
#   ./run_row_slots_ablation.sh --slots 8                # reuse the snapshot
#   ./run_row_slots_ablation.sh --slots 4 --build --only scan
#   ./run_row_slots_ablation.sh --slots 2 --gpu-scan 0 --gpu-lookup 4
#   LANCE_CONTAINER=foo LANCE_CONDA_ENV=bar ./run_row_slots_ablation.sh --slots 2
#
# Logs land beside the Overleaf logs, isolated in a row_slots_ablation/slots<N>/
# subfolder so the paper data is never touched:
#   .../scan/scan_after_insertion/logs/row_slots_ablation/slots<N>/
#   .../lookup/lookup_after_insertion/logs/row_slots_ablation/slots<N>/
set -u

SLOTS=""
DO_BUILD=0
ONLY=""              # scan | lookup | "" (both, in parallel)
GPU_SCAN=0
GPU_LOOKUP=4
REVERT_HEADER=1      # after --build, restore molt_row_slots to the default 4

CONTAINER="${LANCE_CONTAINER:-lucid_burnell}"
CONDA_ENV="${LANCE_CONDA_ENV:-ppopp-dynamic-graph}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${HERE}/.." && pwd)"                       # IPDPS/figure_script
IPDPS="$(cd "${ROOT}/.." && pwd)"                      # IPDPS
BUILD="${IPDPS}/dynamic_datastructure_baselines/LANCE/cpp/build"
HDR="${IPDPS}/dynamic_datastructure_baselines/LANCE/cpp/include/cugraph/molt_graph.hpp"
DATA="$(cd "${IPDPS}/.." && pwd)/real-world-datasets"
SCAN_LOGS="${ROOT}/scan/scan_after_insertion/logs/row_slots_ablation"
LOOK_LOGS="${ROOT}/lookup/lookup_after_insertion/logs/row_slots_ablation"

while [ $# -gt 0 ]; do case "$1" in
  --slots)      SLOTS="$2"; shift 2;;
  --build)      DO_BUILD=1; shift;;
  --only)       ONLY="$2"; shift 2;;
  --gpu-scan)   GPU_SCAN="$2"; shift 2;;
  --gpu-lookup) GPU_LOOKUP="$2"; shift 2;;
  --keep-header) REVERT_HEADER=0; shift;;
  *) echo "unknown argument: $1" >&2; exit 2;;
esac; done
[ -n "${SLOTS}" ] || { echo "need --slots N (e.g. --slots 2)" >&2; exit 2; }

# The two arrival flags and the per-op LANCE flags, byte-for-byte the paper's.
I2="--stream_order bursty --stream_shape alternating --stream_hot 3 --batch_gamma 1.5"
SCAN_LF="--inline_low_degree 1 --partition 1 --iceberg 1 --sector 1 --rmm_pool --scan_work 0 --profile"
LOOK_LF="--inline_low_degree 1 --partition 1 --iceberg 1 --sector 1 --deep_levels 1 --rmm_pool --lookup_mode all --profile"

SCANBIN="MOLT_SCAN_BENCH_i32_s${SLOTS}"
LOOKBIN="MOLT_LOOKUP_BENCH_i32_s${SLOTS}"

if [ "${DO_BUILD}" = 1 ]; then
  echo "[build] molt_row_slots=${SLOTS}, rebuilding scan+lookup benches"
  sed -i -E "s/(inline constexpr uint32_t molt_row_slots[[:space:]]*=[[:space:]]*)[0-9]+/\1${SLOTS}/" "${HDR}"
  docker exec "${CONTAINER}" bash -lc "
    source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
    cd ${BUILD} && ninja MOLT_SCAN_BENCH MOLT_LOOKUP_BENCH &&
    cp MOLT_SCAN_BENCH ${SCANBIN} && cp MOLT_LOOKUP_BENCH ${LOOKBIN}" \
    || { echo "[build] FAILED" >&2; exit 1; }
  if [ "${REVERT_HEADER}" = 1 ]; then
    sed -i -E "s/(inline constexpr uint32_t molt_row_slots[[:space:]]*=[[:space:]]*)[0-9]+/\14/" "${HDR}"
    echo "[build] molt_row_slots restored to default 4 in the header"
  fi
fi

OUTS="${SCAN_LOGS}/slots${SLOTS}"
OUTL="${LOOK_LOGS}/slots${SLOTS}"
mkdir -p "${OUTS}" "${OUTL}"

# tag -> graph args. R-MAT scale 25 at edge factor 16, and the real-world file.
graph_args() {
  case "$1" in
    s25)         echo "--rmat_scale 25 --rmat_edge_factor 16" ;;
    soc-twitter) echo "--file ${DATA}/soc-twitter-2010.csv" ;;
    *) echo "unknown dataset tag: $1" >&2; exit 2 ;;
  esac
}

run_scan() {
  for tag in s25 soc-twitter; do
    local ga; ga="$(graph_args "${tag}")"
    local log="${OUTS}/slots${SLOTS}_scan_${tag}.log"
    echo "# $(date -Is) SCAN slots=${SLOTS} ${tag} pct=10 I2 r=0 windows=10 bin=${SCANBIN}" > "${log}"
    docker exec -e CUDA_VISIBLE_DEVICES="${GPU_SCAN}" "${CONTAINER}" bash -lc "
      source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
      cd ${BUILD}; export LD_PRELOAD=${BUILD}/libcugraph.so
      ./${SCANBIN} ${ga} --pcts 10 --windows 10 ${I2} ${SCAN_LF}" >> "${log}" 2>&1
    echo "# exit=$? scan=$(grep -c '^SCAN' "${log}") profile=$(grep -c '^PROFILE' "${log}")" >> "${log}"
    echo "[scan] ${tag} -> ${log}"
  done
}

run_lookup() {
  for tag in s25 soc-twitter; do
    local ga; ga="$(graph_args "${tag}")"
    for dr in edge vertex; do
      local log="${OUTL}/slots${SLOTS}_lookup_${tag}_${dr}_p50.log"
      echo "# $(date -Is) LOOKUP slots=${SLOTS} ${tag} pct=50 I2 windows=50 slide from=base mix=mixed draw=${dr} mode=all bin=${LOOKBIN}" > "${log}"
      docker exec -e CUDA_VISIBLE_DEVICES="${GPU_LOOKUP}" "${CONTAINER}" bash -lc "
        source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
        cd ${BUILD}; export LD_PRELOAD=${BUILD}/libcugraph.so
        ./${LOOKBIN} ${ga} --pcts 50 --windows 50 --queries 1048576 \
          --lookup_mix mixed --lookup_draw ${dr} --lookup_from base --lookup_history slide \
          ${I2} ${LOOK_LF}" >> "${log}" 2>&1
      echo "# exit=$? lookup=$(grep -c '^LOOKUP' "${log}") profile=$(grep -c '^PROFILE' "${log}")" >> "${log}"
      echo "[lookup] ${tag} ${dr} -> ${log}"
    done
  done
}

case "${ONLY}" in
  scan)   run_scan ;;
  lookup) run_lookup ;;
  *)      run_scan & run_lookup & wait ;;
esac
echo "=== slots=${SLOTS} row-slot ablation done ==="
