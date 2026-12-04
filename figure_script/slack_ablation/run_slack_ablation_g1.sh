#!/usr/bin/env bash
# Run slack ablation (div=4 and div=16) at g=1 (molt_slow_growth_ablation_64=true, floor=1*prev_buckets),
# writing into isolated div4_g1/ and div16_g1/ subfolders without touching old div4/div8/div16 logs.
# Restores header divisor to 8 and rebuilds default binaries at the end.
set -euo pipefail

CONTAINER="${LANCE_CONTAINER:-nice_newton}"
CONDA_ENV="${LANCE_CONDA_ENV:-ppopp-dynamic-graph}"
GPU_INSERT=1
GPU_SCAN=2
GPU_LOOKUP=3
REPEATS=5

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${HERE}/.." && pwd)"
IPDPS="$(cd "${ROOT}/.." && pwd)"
BUILD="${IPDPS}/dynamic_datastructure_baselines/LANCE/cpp/build"
HDR="${IPDPS}/dynamic_datastructure_baselines/LANCE/cpp/include/cugraph/molt_graph.hpp"
DATA="$(cd "${IPDPS}/.." && pwd)/real-world-datasets"
INS_LOGS="${ROOT}/Insertion/insertion_memory_and_runtime/logs/slack_ablation"
SCAN_LOGS="${ROOT}/scan/scan_after_insertion/logs/slack_ablation"
LOOK_LOGS="${ROOT}/lookup/lookup_after_insertion/logs/slack_ablation"

I2="--stream_order bursty --stream_shape alternating --stream_hot 3 --batch_gamma 1.5"
INS_LF="--inline_low_degree 1 --partition 1 --iceberg 1 --sector 1 --deep_levels 1 --rmm_pool"
SCAN_LF="--inline_low_degree 1 --partition 1 --iceberg 1 --sector 1 --rmm_pool --scan_work 0 --profile"
LOOK_LF="--inline_low_degree 1 --partition 1 --iceberg 1 --sector 1 --deep_levels 1 --rmm_pool --lookup_mode all --profile"

cleanup() {
  sed -i -E "s#(return cap - cap / )[0-9]+;#\18;#" "${HDR}"
}
trap cleanup EXIT

graph_args() {
  case "$1" in
    s25)         echo "--rmat_scale 25 --rmat_edge_factor 16" ;;
    soc-twitter) echo "--file ${DATA}/soc-twitter-2010.csv" ;;
    *) echo "unknown dataset tag: $1" >&2; exit 2 ;;
  esac
}

run_one_div() {
  local DIV="$1"
  local TAG="div${DIV}_g1"
  echo "=== [$(date -Is)] Building ${TAG} (delta=1/${DIV}, g=1) ==="
  sed -i -E "s#(return cap - cap / )[0-9]+;#\1${DIV};#" "${HDR}"
  grep -n "return cap - cap /\|auto const floor\|molt_slow_growth_ablation" "${HDR}" | sed 's/^/[build] /'
  docker exec "${CONTAINER}" bash -lc "
    source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
    cd ${BUILD} && ninja MOLT_INSERTION_BENCH MOLT_SCAN_BENCH MOLT_LOOKUP_BENCH"
  echo "=== [$(date -Is)] Build OK for ${TAG} ==="

  local OUTI="${INS_LOGS}/${TAG}"
  local OUTS="${SCAN_LOGS}/${TAG}"
  local OUTL="${LOOK_LOGS}/${TAG}"
  mkdir -p "${OUTI}" "${OUTS}" "${OUTL}"

  (
    for tag in s25 soc-twitter; do
      local ga; ga="$(graph_args "${tag}")"
      local log="${OUTI}/${TAG}_insert_${tag}.log"
      echo "# $(date -Is) INSERT div=${DIV} g=1 ${tag} pct=10 I2 stream_windows=10 repeats=${REPEATS} (+1 warmup)" > "${log}"
      for rep in $(seq 0 "${REPEATS}"); do
        echo "----- rep=${rep}$([ "${rep}" = 0 ] && echo ' (warmup, discard)')" >> "${log}"
        docker exec -e CUDA_VISIBLE_DEVICES="${GPU_INSERT}" "${CONTAINER}" bash -lc "
          source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
          cd ${BUILD}; export LD_PRELOAD=${BUILD}/libcugraph.so
          ./MOLT_INSERTION_BENCH ${ga} --pct 10 --stream_windows 10 ${I2} ${INS_LF}" >> "${log}" 2>&1 || true
        echo "# rep=${rep} exit=$?" >> "${log}"
      done
      echo "[$(date -Is)] [insert] ${TAG} ${tag} done"
    done
  ) &
  local pid_ins=$!

  (
    for tag in s25 soc-twitter; do
      local ga; ga="$(graph_args "${tag}")"
      local log="${OUTS}/${TAG}_scan_${tag}.log"
      echo "# $(date -Is) SCAN div=${DIV} g=1 ${tag} pct=10 I2 r=0 windows=10" > "${log}"
      docker exec -e CUDA_VISIBLE_DEVICES="${GPU_SCAN}" "${CONTAINER}" bash -lc "
        source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
        cd ${BUILD}; export LD_PRELOAD=${BUILD}/libcugraph.so
        ./MOLT_SCAN_BENCH ${ga} --pcts 10 --windows 10 ${I2} ${SCAN_LF}" >> "${log}" 2>&1 || true
      echo "# exit=$? scan=$(grep -c '^SCAN' "${log}") profile=$(grep -c '^PROFILE' "${log}")" >> "${log}"
      echo "[$(date -Is)] [scan] ${TAG} ${tag} done"
    done
  ) &
  local pid_scn=$!

  (
    for tag in s25 soc-twitter; do
      local ga; ga="$(graph_args "${tag}")"
      for dr in edge vertex; do
        local log="${OUTL}/${TAG}_lookup_${tag}_${dr}_p50.log"
        echo "# $(date -Is) LOOKUP div=${DIV} g=1 ${tag} pct=50 I2 windows=50 slide from=base mix=mixed draw=${dr} mode=all repeats=${REPEATS}" > "${log}"
        for rep in $(seq 1 "${REPEATS}"); do
          echo "----- rep=${rep}" >> "${log}"
          docker exec -e CUDA_VISIBLE_DEVICES="${GPU_LOOKUP}" "${CONTAINER}" bash -lc "
            source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
            cd ${BUILD}; export LD_PRELOAD=${BUILD}/libcugraph.so
            ./MOLT_LOOKUP_BENCH ${ga} --pcts 50 --windows 50 --queries 1048576 \
              --lookup_mix mixed --lookup_draw ${dr} --lookup_from base --lookup_history slide \
              ${I2} ${LOOK_LF}" >> "${log}" 2>&1 || true
          echo "# rep=${rep} exit=$?" >> "${log}"
        done
        echo "[$(date -Is)] [lookup] ${TAG} ${tag} ${dr} done"
      done
    done
  ) &
  local pid_lok=$!

  wait "${pid_ins}" "${pid_scn}" "${pid_lok}"
  echo "=== [$(date -Is)] Finished ${TAG} ==="
}

run_one_div 4
run_one_div 16

echo "=== [$(date -Is)] Restoring divisor=8 (g=1 default) and rebuilding ==="
sed -i -E "s#(return cap - cap / )[0-9]+;#\18;#" "${HDR}"
docker exec "${CONTAINER}" bash -lc "
  source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
  cd ${BUILD} && ninja MOLT_INSERTION_BENCH MOLT_SCAN_BENCH MOLT_LOOKUP_BENCH"
echo "=== [$(date -Is)] ALL DONE ==="
