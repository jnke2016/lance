#!/usr/bin/env bash
#
# LOAD-FACTOR (slack / headroom) ablation for LANCE.
#
# molt_bucket_load() in
#   dynamic_datastructure_baselines/LANCE/cpp/include/cugraph/molt_graph.hpp
# returns `cap - cap / DIV`, i.e. the keys a 128 B bucket is TARGETED with
# against its capacity. DIV is the slack divisor delta:
#   DIV = 16  ->  delta = 1/16  ->  30 of 32 slots (tighter, less memory)
#   DIV = 8   ->  delta = 1/8   ->  28 of 32 slots (DEFAULT, the paper)
#   DIV = 4   ->  delta = 1/4   ->  24 of 32 slots (looser, fewer collisions)
#
# Unlike the row-slot study, this value is baked into the INSERT/BUILD DEVICE
# kernels, which live in libcugraph.so (molt_build.cuh, molt_reclaim.cuh), not
# only in the bench translation unit. The benches load that library through
# LD_PRELOAD, so a snapshotted bench alone does NOT capture the setting: the
# library it preloads does. This runner therefore BUILDS AND RUNS each DIV in
# one shot against its own freshly built libcugraph.so, rather than snapshotting
# binaries for later reuse the way the row-slot runner can.
#
# It restores the header to the default 8 at the end (git tree clean). The
# live libcugraph.so is left reflecting the LAST --div built; run --div 8
# (the default) last, or rebuild the default, before taking any paper number.
#
# OPERATIONS, each the paper's own cell restricted to one pct and two datasets:
#   insert = Figure 1 cell : --pct 10, --stream_windows 10, I2 burst, best-of-5
#            (one discarded warm-up), LANCE_FLAGS. Reports STREAM insert_ms and
#            total_MiB.
#   scan   = Figure 3 cell : --pcts 10, --windows 10, whole-graph (r=0), I2,
#            --profile. SCAN lines + PROFILE memory.
#   lookup = Figure 4 cell : --pcts 50, --windows 50, slide/base/mixed,
#            draws {edge,vertex}, --lookup_mode all, I2, --profile, 5 repeats.
#
# DATASETS: synthetic R-MAT scale 25 (edge factor 16) and real soc-twitter-2010.
#
# USAGE
#   ./run_slack_ablation.sh --div 16            # build+run delta=1/16
#   ./run_slack_ablation.sh --div 8             # build+run default delta=1/8
#   ./run_slack_ablation.sh --div 4 --only lookup
#   ./run_slack_ablation.sh --div 16 --gpu-insert 1 --gpu-scan 2 --gpu-lookup 3
#   LANCE_CONTAINER=foo LANCE_CONDA_ENV=bar ./run_slack_ablation.sh --div 16
#
# Logs land beside the Overleaf logs, isolated in a slack_ablation/div<N>/
# subfolder so paper data is never touched:
#   .../Insertion/insertion_memory_and_runtime/logs/slack_ablation/div<N>/
#   .../scan/scan_after_insertion/logs/slack_ablation/div<N>/
#   .../lookup/lookup_after_insertion/logs/slack_ablation/div<N>/
set -u

DIV=""
ONLY=""              # insert | scan | lookup | "" (all three, in parallel)
GPU_INSERT=1
GPU_SCAN=2
GPU_LOOKUP=3
REVERT_HEADER=1      # after the run, restore the divisor to the default 8
REPEATS=5            # insert/lookup best-of-N (one extra warm-up on top)

CONTAINER="${LANCE_CONTAINER:-eager_tesla}"
CONDA_ENV="${LANCE_CONDA_ENV:-ppopp-dynamic-graph}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${HERE}/.." && pwd)"                       # IPDPS/figure_script
IPDPS="$(cd "${ROOT}/.." && pwd)"                      # IPDPS
BUILD="${IPDPS}/dynamic_datastructure_baselines/LANCE/cpp/build"
HDR="${IPDPS}/dynamic_datastructure_baselines/LANCE/cpp/include/cugraph/molt_graph.hpp"
DATA="$(cd "${IPDPS}/.." && pwd)/real-world-datasets"
INS_LOGS="${ROOT}/Insertion/insertion_memory_and_runtime/logs/slack_ablation"
SCAN_LOGS="${ROOT}/scan/scan_after_insertion/logs/slack_ablation"
LOOK_LOGS="${ROOT}/lookup/lookup_after_insertion/logs/slack_ablation"

while [ $# -gt 0 ]; do case "$1" in
  --div)        DIV="$2"; shift 2;;
  --only)       ONLY="$2"; shift 2;;
  --gpu-insert) GPU_INSERT="$2"; shift 2;;
  --gpu-scan)   GPU_SCAN="$2"; shift 2;;
  --gpu-lookup) GPU_LOOKUP="$2"; shift 2;;
  --repeats)    REPEATS="$2"; shift 2;;
  --keep-header) REVERT_HEADER=0; shift;;
  *) echo "unknown argument: $1" >&2; exit 2;;
esac; done
[ -n "${DIV}" ] || { echo "need --div N (e.g. --div 16)" >&2; exit 2; }

# The arrival model (I2 burst) and the per-op LANCE flags, byte-for-byte the
# paper's. iceberg stays 1 (the shipped default); this study varies only slack.
I2="--stream_order bursty --stream_shape alternating --stream_hot 3 --batch_gamma 1.5"
INS_LF="--inline_low_degree 1 --partition 1 --iceberg 1 --sector 1 --deep_levels 1 --rmm_pool"
SCAN_LF="--inline_low_degree 1 --partition 1 --iceberg 1 --sector 1 --rmm_pool --scan_work 0 --profile"
LOOK_LF="--inline_low_degree 1 --partition 1 --iceberg 1 --sector 1 --deep_levels 1 --rmm_pool --lookup_mode all --profile"

# ---------------------------------------------------------------- build
echo "[build] molt_bucket_load divisor = ${DIV} (delta = 1/${DIV}); rebuilding lib + benches"
sed -i -E "s#(return cap - cap / )[0-9]+;#\1${DIV};#" "${HDR}"
grep -n "return cap - cap /" "${HDR}" | sed 's/^/[build]   /'
docker exec "${CONTAINER}" bash -lc "
  source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
  cd ${BUILD} && ninja MOLT_INSERTION_BENCH MOLT_SCAN_BENCH MOLT_LOOKUP_BENCH" \
  || { echo "[build] FAILED" >&2; [ "${REVERT_HEADER}" = 1 ] && sed -i -E "s#(return cap - cap / )[0-9]+;#\18;#" "${HDR}"; exit 1; }
echo "[build] OK (lib + benches reflect delta = 1/${DIV})"

OUTI="${INS_LOGS}/div${DIV}"
OUTS="${SCAN_LOGS}/div${DIV}"
OUTL="${LOOK_LOGS}/div${DIV}"
mkdir -p "${OUTI}" "${OUTS}" "${OUTL}"

graph_args() {
  case "$1" in
    s25)         echo "--rmat_scale 25 --rmat_edge_factor 16" ;;
    soc-twitter) echo "--file ${DATA}/soc-twitter-2010.csv" ;;
    *) echo "unknown dataset tag: $1" >&2; exit 2 ;;
  esac
}

# ---------------------------------------------------------------- insert
run_insert() {
  for tag in s25 soc-twitter; do
    local ga; ga="$(graph_args "${tag}")"
    local log="${OUTI}/div${DIV}_insert_${tag}.log"
    echo "# $(date -Is) INSERT div=${DIV} ${tag} pct=10 I2 stream_windows=10 repeats=${REPEATS} (+1 warmup)" > "${log}"
    # one discarded warm-up (cold CUDA context + first RMM pool carve) then
    # REPEATS fresh processes; the minimum over the REPEATS is the estimate.
    for rep in $(seq 0 "${REPEATS}"); do
      echo "----- rep=${rep}$([ "${rep}" = 0 ] && echo ' (warmup, discard)')" >> "${log}"
      docker exec -e CUDA_VISIBLE_DEVICES="${GPU_INSERT}" "${CONTAINER}" bash -lc "
        source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
        cd ${BUILD}; export LD_PRELOAD=${BUILD}/libcugraph.so
        ./MOLT_INSERTION_BENCH ${ga} --pct 10 --stream_windows 10 ${I2} ${INS_LF}" >> "${log}" 2>&1
      echo "# rep=${rep} exit=$?" >> "${log}"
    done
    echo "[insert] ${tag} -> ${log}"
  done
}

# ---------------------------------------------------------------- scan
run_scan() {
  for tag in s25 soc-twitter; do
    local ga; ga="$(graph_args "${tag}")"
    local log="${OUTS}/div${DIV}_scan_${tag}.log"
    echo "# $(date -Is) SCAN div=${DIV} ${tag} pct=10 I2 r=0 windows=10" > "${log}"
    docker exec -e CUDA_VISIBLE_DEVICES="${GPU_SCAN}" "${CONTAINER}" bash -lc "
      source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
      cd ${BUILD}; export LD_PRELOAD=${BUILD}/libcugraph.so
      ./MOLT_SCAN_BENCH ${ga} --pcts 10 --windows 10 ${I2} ${SCAN_LF}" >> "${log}" 2>&1
    echo "# exit=$? scan=$(grep -c '^SCAN' "${log}") profile=$(grep -c '^PROFILE' "${log}")" >> "${log}"
    echo "[scan] ${tag} -> ${log}"
  done
}

# ---------------------------------------------------------------- lookup
run_lookup() {
  for tag in s25 soc-twitter; do
    local ga; ga="$(graph_args "${tag}")"
    for dr in edge vertex; do
      local log="${OUTL}/div${DIV}_lookup_${tag}_${dr}_p50.log"
      echo "# $(date -Is) LOOKUP div=${DIV} ${tag} pct=50 I2 windows=50 slide from=base mix=mixed draw=${dr} mode=all repeats=${REPEATS}" > "${log}"
      for rep in $(seq 1 "${REPEATS}"); do
        echo "----- rep=${rep}" >> "${log}"
        docker exec -e CUDA_VISIBLE_DEVICES="${GPU_LOOKUP}" "${CONTAINER}" bash -lc "
          source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
          cd ${BUILD}; export LD_PRELOAD=${BUILD}/libcugraph.so
          ./MOLT_LOOKUP_BENCH ${ga} --pcts 50 --windows 50 --queries 1048576 \
            --lookup_mix mixed --lookup_draw ${dr} --lookup_from base --lookup_history slide \
            ${I2} ${LOOK_LF}" >> "${log}" 2>&1
        echo "# rep=${rep} exit=$?" >> "${log}"
      done
      echo "[lookup] ${tag} ${dr} -> ${log}"
    done
  done
}

case "${ONLY}" in
  insert) run_insert ;;
  scan)   run_scan ;;
  lookup) run_lookup ;;
  *)      run_insert & run_scan & run_lookup & wait ;;
esac

if [ "${REVERT_HEADER}" = 1 ]; then
  sed -i -E "s#(return cap - cap / )[0-9]+;#\18;#" "${HDR}"
  echo "[cleanup] header divisor restored to default 8 (git tree clean)"
  echo "[cleanup] NOTE: live libcugraph.so still reflects delta=1/${DIV}; rebuild default before any paper run"
fi
echo "=== div=${DIV} (delta=1/${DIV}) slack ablation done ==="
