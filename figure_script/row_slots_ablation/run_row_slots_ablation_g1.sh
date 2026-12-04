#!/usr/bin/env bash
# Run row-slots (routing-table size) ablation (slots=2 [16 B] and slots=8 [64 B])
# at g=1 (molt_slow_growth_ablation_64=true, floor=1*prev_buckets, delta=1/8),
# writing into isolated slots2_g1/ and slots8_g1/ subfolders without touching
# old slots2/slots4/slots8 logs. Restores molt_row_slots=4 and rebuilds default
# binaries at the end.
set -euo pipefail

CONTAINER="${LANCE_CONTAINER:-nice_newton}"
CONDA_ENV="${LANCE_CONDA_ENV:-ppopp-dynamic-graph}"
REPEATS=5

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${HERE}/.." && pwd)"
IPDPS="$(cd "${ROOT}/.." && pwd)"
BUILD="${IPDPS}/dynamic_datastructure_baselines/LANCE/cpp/build"
HDR="${IPDPS}/dynamic_datastructure_baselines/LANCE/cpp/include/cugraph/molt_graph.hpp"
DATA="$(cd "${IPDPS}/.." && pwd)/real-world-datasets"
SCAN_LOGS="${ROOT}/scan/scan_after_insertion/logs/row_slots_ablation"
LOOK_LOGS="${ROOT}/lookup/lookup_after_insertion/logs/row_slots_ablation"

I2="--stream_order bursty --stream_shape alternating --stream_hot 3 --batch_gamma 1.5"
SCAN_LF="--inline_low_degree 1 --partition 1 --iceberg 1 --sector 1 --rmm_pool --scan_work 0 --profile"
LOOK_LF="--inline_low_degree 1 --partition 1 --iceberg 1 --sector 1 --deep_levels 1 --rmm_pool --lookup_mode all --profile"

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

run_lookup_one() {
  local SLOTS="$1" TAG="$2" DS="$3" DR="$4" GPU="$5" OUTL="$6"
  local ga; ga="$(graph_args "${DS}")"
  local log="${OUTL}/${TAG}_lookup_${DS}_${DR}_p50.log"
  echo "# $(date -Is) LOOKUP slots=${SLOTS} g=1 ${DS} pct=50 I2 windows=50 slide from=base mix=mixed draw=${DR} mode=all repeats=${REPEATS}" > "${log}"
  for rep in $(seq 1 "${REPEATS}"); do
    echo "----- rep=${rep}" >> "${log}"
    docker exec -e CUDA_VISIBLE_DEVICES="${GPU}" "${CONTAINER}" bash -lc "
      source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
      cd ${BUILD}; export LD_PRELOAD=${BUILD}/libcugraph.so
      ./MOLT_LOOKUP_BENCH ${ga} --pcts 50 --windows 50 --queries 1048576 \
        --lookup_mix mixed --lookup_draw ${DR} --lookup_from base --lookup_history slide \
        ${I2} ${LOOK_LF}" >> "${log}" 2>&1 || true
    echo "# rep=${rep} exit=$?" >> "${log}"
  done
  echo "[$(date -Is)] [lookup] ${TAG} ${DS} ${DR} done"
}

run_one_slots() {
  local SLOTS="$1"
  local TAG="slots${SLOTS}_g1"
  echo "=== [$(date -Is)] Building ${TAG} (molt_row_slots=${SLOTS}, g=1, delta=1/8) ==="
  sed -i -E "s/(inline constexpr uint32_t molt_row_slots[[:space:]]*=[[:space:]]*)[0-9]+/\1${SLOTS}/" "${HDR}"
  grep -n "molt_row_slots\s*=\|return cap - cap /\|molt_slow_growth_ablation" "${HDR}" | sed 's/^/[build] /'
  docker exec "${CONTAINER}" bash -lc "
    source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
    cd ${BUILD} && ninja MOLT_SCAN_BENCH MOLT_LOOKUP_BENCH"
  echo "=== [$(date -Is)] Build OK for ${TAG} ==="

  local OUTS="${SCAN_LOGS}/${TAG}"
  local OUTL="${LOOK_LOGS}/${TAG}"
  mkdir -p "${OUTS}" "${OUTL}"

  (
    for tag in s25 soc-twitter; do
      local ga; ga="$(graph_args "${tag}")"
      local log="${OUTS}/${TAG}_scan_${tag}.log"
      echo "# $(date -Is) SCAN slots=${SLOTS} g=1 ${tag} pct=10 I2 r=0 windows=10" > "${log}"
      docker exec -e CUDA_VISIBLE_DEVICES=0 "${CONTAINER}" bash -lc "
        source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
        cd ${BUILD}; export LD_PRELOAD=${BUILD}/libcugraph.so
        ./MOLT_SCAN_BENCH ${ga} --pcts 10 --windows 10 ${I2} ${SCAN_LF}" >> "${log}" 2>&1 || true
      echo "# exit=$? scan=$(grep -c '^SCAN' "${log}") profile=$(grep -c '^PROFILE' "${log}")" >> "${log}"
      echo "[$(date -Is)] [scan] ${TAG} ${tag} done"
    done
  ) &
  local pid_scn=$!

  run_lookup_one "${SLOTS}" "${TAG}" s25 edge 1 "${OUTL}" &
  local pid_l1=$!
  run_lookup_one "${SLOTS}" "${TAG}" s25 vertex 2 "${OUTL}" &
  local pid_l2=$!
  run_lookup_one "${SLOTS}" "${TAG}" soc-twitter edge 3 "${OUTL}" &
  local pid_l3=$!
  run_lookup_one "${SLOTS}" "${TAG}" soc-twitter vertex 4 "${OUTL}" &
  local pid_l4=$!

  wait "${pid_scn}" "${pid_l1}" "${pid_l2}" "${pid_l3}" "${pid_l4}"
  echo "=== [$(date -Is)] Finished ${TAG} ==="
}

run_one_slots 2
run_one_slots 8

echo "=== [$(date -Is)] Restoring molt_row_slots=4 (g=1 default) and rebuilding ==="
sed -i -E "s/(inline constexpr uint32_t molt_row_slots[[:space:]]*=[[:space:]]*)[0-9]+/\14/" "${HDR}"
docker exec "${CONTAINER}" bash -lc "
  source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
  cd ${BUILD} && ninja MOLT_SCAN_BENCH MOLT_LOOKUP_BENCH"
echo "=== [$(date -Is)] ALL DONE ==="
