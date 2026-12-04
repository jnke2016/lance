#!/usr/bin/env bash
# Run MOLT_INSERTION_BENCH for slots=2 (16 B) and slots=8 (64 B) at g=1, delta=1/8
# to obtain measured STREAM total_MiB / total_B_per_edge matching Figures 15-16.
# Restores molt_row_slots=4 and rebuilds default binary at the end.
set -euo pipefail

CONTAINER="${LANCE_CONTAINER:-nice_newton}"
CONDA_ENV="${LANCE_CONDA_ENV:-ppopp-dynamic-graph}"
REPEATS="${REPEATS:-1}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${HERE}/.." && pwd)"
IPDPS="$(cd "${ROOT}/.." && pwd)"
BUILD="${IPDPS}/dynamic_datastructure_baselines/LANCE/cpp/build"
HDR="${IPDPS}/dynamic_datastructure_baselines/LANCE/cpp/include/cugraph/molt_graph.hpp"
DATA="$(cd "${IPDPS}/.." && pwd)/real-world-datasets"
INS_LOGS="${ROOT}/Insertion/insertion_memory_and_runtime/logs/row_slots_ablation"

I2="--stream_order bursty --stream_shape alternating --stream_hot 3 --batch_gamma 1.5"
INS_LF="--inline_low_degree 1 --partition 1 --iceberg 1 --sector 1 --deep_levels 1 --rmm_pool"

cleanup() {
  sed -i -E "s/(inline constexpr uint32_t molt_row_slots[[:space:]]*=[[:space:]]*)[0-9]+/\14/" "${HDR}"
}
trap cleanup EXIT

graph_args() {
  case "$1" in
    s25)         echo "--rmat_scale 25 --rmat_edge_factor 16" ;;
    soc-twitter) echo "--file ${DATA}/soc-twitter-2010.csv" ;;
    *) echo "unknown dataset tag: $1" >&2; exit 2 ;;
  esac
}

run_one_ds() {
  local SLOTS="$1" TAG="$2" DS="$3" GPU="$4" OUTI="$5"
  local ga; ga="$(graph_args "${DS}")"
  local log="${OUTI}/${TAG}_insert_${DS}.log"
  echo "# $(date -Is) INSERT slots=${SLOTS} g=1 ${DS} pct=10 I2 stream_windows=10 repeats=${REPEATS} (+1 warmup)" > "${log}"
  for rep in $(seq 0 "${REPEATS}"); do
    echo "----- rep=${rep}$([ "${rep}" = 0 ] && echo ' (warmup, discard)')" >> "${log}"
    docker exec -e CUDA_VISIBLE_DEVICES="${GPU}" "${CONTAINER}" bash -lc "
      source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
      cd ${BUILD}; export LD_PRELOAD=${BUILD}/libcugraph.so
      ./MOLT_INSERTION_BENCH ${ga} --pct 10 --stream_windows 10 ${I2} ${INS_LF}" >> "${log}" 2>&1 || true
    echo "# rep=${rep} exit=$?" >> "${log}"
  done
  echo "[$(date -Is)] [insert] ${TAG} ${DS} done"
}

run_one_slots() {
  local SLOTS="$1"
  local TAG="slots${SLOTS}_g1"
  echo "=== [$(date -Is)] Building ${TAG} (molt_row_slots=${SLOTS}, g=1, delta=1/8) ==="
  sed -i -E "s/(inline constexpr uint32_t molt_row_slots[[:space:]]*=[[:space:]]*)[0-9]+/\1${SLOTS}/" "${HDR}"
  docker exec "${CONTAINER}" bash -lc "
    source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
    cd ${BUILD} && ninja MOLT_INSERTION_BENCH"
  local OUTI="${INS_LOGS}/${TAG}"
  mkdir -p "${OUTI}"
  run_one_ds "${SLOTS}" "${TAG}" s25 0 "${OUTI}" &
  local p1=$!
  run_one_ds "${SLOTS}" "${TAG}" soc-twitter 1 "${OUTI}" &
  local p2=$!
  wait "${p1}" "${p2}"
  echo "=== [$(date -Is)] Finished ${TAG} ==="
}

SLOTS_LIST=("$@")
if [ "${#SLOTS_LIST[@]}" -eq 0 ]; then
  SLOTS_LIST=(2 8)
fi
for s in "${SLOTS_LIST[@]}"; do
  run_one_slots "${s}"
done

echo "=== [$(date -Is)] Restoring molt_row_slots=4 and rebuilding ==="
sed -i -E "s/(inline constexpr uint32_t molt_row_slots[[:space:]]*=[[:space:]]*)[0-9]+/\14/" "${HDR}"
docker exec "${CONTAINER}" bash -lc "
  source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
  cd ${BUILD} && ninja MOLT_INSERTION_BENCH"
echo "=== [$(date -Is)] ALL DONE ==="
