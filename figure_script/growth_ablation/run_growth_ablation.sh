#!/usr/bin/env bash
#
# NEW-LEVEL GROWTH-FACTOR ablation for LANCE.
#
# molt_level_buckets() in
#   dynamic_datastructure_baselines/LANCE/cpp/include/cugraph/molt_graph.hpp
# floors every NEW level (spilled when a batch overflows a partitioned / high-
# degree hub) at g x the previous level's bucket count:
#
#     auto const floor = static_cast<molt_unit_t>(2) * prev_buckets;   // g = 2
#     return (need > floor) ? need : floor;
#
# g is the geometric growth factor. A new level gets max(demand, g x prev):
#   g = 1.5  ->  slower growth: tighter memory, but more spills + deeper trees
#   g = 2    ->  DEFAULT (the paper). Logarithmic level count, the knee.
#   g = 3    ->  faster growth: fewer spills + shallower trees, more waste
#   g = 4    ->  fastest: fewest spills, shallowest, most over-allocation
#
# Like the slack study (and unlike the row-slot one), this value is baked into
# the INSERT/BUILD DEVICE kernels in libcugraph.so (molt_build.cuh,
# molt_insert_partition.cuh, molt_reclaim.cuh), not only the bench TU. So each g
# is BUILT AND RUN in one shot against its own freshly built libcugraph.so.
#
# NOTE: g = 2 is the ALL-DEFAULTS point, byte-for-byte identical to the slack
# study's div8 run (default bucket load AND default growth factor). Reuse those
# logs as the g=2 baseline rather than re-running it.
#
# It restores the header to the default g=2 at the end (git tree clean). The
# live libcugraph.so is left reflecting the LAST --factor built; rebuild the
# default before taking any paper number.
#
# OPERATIONS (identical configs to the slack study, so the two are comparable):
#   insert = --pct 10, --stream_windows 10, I2 burst, best-of-5 (+1 warmup).
#   scan   = --pcts 10, --windows 10, whole-graph (r=0), I2, --profile.
#   lookup = --pcts 50, --windows 50, slide/base/mixed, {edge,vertex}, mode=all,
#            I2, --profile, 5 repeats.
#
# DATASETS: synthetic R-MAT scale 25 (edge factor 16) and real soc-twitter-2010.
#
# USAGE
#   ./run_growth_ablation.sh --factor 1.5
#   ./run_growth_ablation.sh --factor 3 --only lookup
#   ./run_growth_ablation.sh --factor 4 --gpu-insert 1 --gpu-scan 2 --gpu-lookup 3
#   LANCE_CONTAINER=foo LANCE_CONDA_ENV=bar ./run_growth_ablation.sh --factor 1.5
#
# Logs land beside the Overleaf logs, isolated in a growth_ablation/g<tag>/
# subfolder (tag: 1.5->1p5):
#   .../Insertion/insertion_memory_and_runtime/logs/growth_ablation/g<tag>/
#   .../scan/scan_after_insertion/logs/growth_ablation/g<tag>/
#   .../lookup/lookup_after_insertion/logs/growth_ablation/g<tag>/
set -u

FACTOR=""
ONLY=""              # insert | scan | lookup | "" (all three, in parallel)
GPU_INSERT=1
GPU_SCAN=2
GPU_LOOKUP=3
REVERT_HEADER=1      # after the run, restore the growth factor to the default 2
REPEATS=5            # insert/lookup best-of-N (one extra warm-up on top)

CONTAINER="${LANCE_CONTAINER:-nice_newton}"
CONDA_ENV="${LANCE_CONDA_ENV:-ppopp-dynamic-graph}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${HERE}/.." && pwd)"                       # IPDPS/figure_script
IPDPS="$(cd "${ROOT}/.." && pwd)"                      # IPDPS
BUILD="${IPDPS}/dynamic_datastructure_baselines/LANCE/cpp/build"
HDR="${IPDPS}/dynamic_datastructure_baselines/LANCE/cpp/include/cugraph/molt_graph.hpp"
DATA="$(cd "${IPDPS}/.." && pwd)/real-world-datasets"
INS_LOGS="${ROOT}/Insertion/insertion_memory_and_runtime/logs/growth_ablation"
SCAN_LOGS="${ROOT}/scan/scan_after_insertion/logs/growth_ablation"
LOOK_LOGS="${ROOT}/lookup/lookup_after_insertion/logs/growth_ablation"

# The floor expression written into molt_level_buckets for a given factor, and
# the default used to restore. 1.5 is integer math: (3 * prev) / 2.
DEFAULT_EXPR="static_cast<molt_unit_t>(2) * prev_buckets"
floor_expr() {
  case "$1" in
    1)   echo "static_cast<molt_unit_t>(1) * prev_buckets" ;;
    1.5) echo "(static_cast<molt_unit_t>(3) * prev_buckets) / static_cast<molt_unit_t>(2)" ;;
    2)   echo "static_cast<molt_unit_t>(2) * prev_buckets" ;;
    3)   echo "static_cast<molt_unit_t>(3) * prev_buckets" ;;
    4)   echo "static_cast<molt_unit_t>(4) * prev_buckets" ;;
    *) echo "unsupported factor: $1 (use 1, 1.5, 2, 3, 4)" >&2; exit 2 ;;
  esac
}

while [ $# -gt 0 ]; do case "$1" in
  --factor)     FACTOR="$2"; shift 2;;
  --only)       ONLY="$2"; shift 2;;
  --gpu-insert) GPU_INSERT="$2"; shift 2;;
  --gpu-scan)   GPU_SCAN="$2"; shift 2;;
  --gpu-lookup) GPU_LOOKUP="$2"; shift 2;;
  --repeats)    REPEATS="$2"; shift 2;;
  --keep-header) REVERT_HEADER=0; shift;;
  *) echo "unknown argument: $1" >&2; exit 2;;
esac; done
[ -n "${FACTOR}" ] || { echo "need --factor F (e.g. --factor 1.5)" >&2; exit 2; }
TAG="g${FACTOR/./p}"                                   # 1.5 -> g1p5, 3 -> g3
EXPR="$(floor_expr "${FACTOR}")"
# g<2 needs a wide-overflow-word code path. g=1.5 uses the uint32 word / 32-level
# cap (SLOW); g=1 grows levels linearly and overflows 32, so it uses the uint64
# word / 64-level cap (SLOW64). Everything else keeps the paper's uint16 / 16.
case "${FACTOR}" in
  1)   SLOW="false"; SLOW64="true"  ;;
  1.5) SLOW="true";  SLOW64="false" ;;
  *)   SLOW="false"; SLOW64="false" ;;
esac

# The arrival model (I2 burst) and the per-op LANCE flags, byte-for-byte the
# paper's and identical to the slack study so the two ablations are comparable.
I2="--stream_order bursty --stream_shape alternating --stream_hot 3 --batch_gamma 1.5"
INS_LF="--inline_low_degree 1 --partition 1 --iceberg 1 --sector 1 --deep_levels 1 --rmm_pool"
SCAN_LF="--inline_low_degree 1 --partition 1 --iceberg 1 --sector 1 --rmm_pool --scan_work 0 --profile"
LOOK_LF="--inline_low_degree 1 --partition 1 --iceberg 1 --sector 1 --deep_levels 1 --rmm_pool --lookup_mode all --profile"

# ---------------------------------------------------------------- build
echo "[build] molt_level_buckets growth factor g = ${FACTOR} (slow_growth=${SLOW} slow_growth_64=${SLOW64}); rebuilding lib + benches"
sed -i -E "s#( *auto const floor  *= *).*;#\1${EXPR};#" "${HDR}"
sed -i -E "s#(inline constexpr bool molt_slow_growth_ablation)( *= *)(true|false);#\1\2${SLOW};#" "${HDR}"
sed -i -E "s#(inline constexpr bool molt_slow_growth_ablation_64)( *= *)(true|false);#\1\2${SLOW64};#" "${HDR}"
grep -n "auto const floor\|molt_slow_growth_ablation" "${HDR}" | sed 's/^/[build]   /'
docker exec "${CONTAINER}" bash -lc "
  source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
  cd ${BUILD} && ninja MOLT_INSERTION_BENCH MOLT_SCAN_BENCH MOLT_LOOKUP_BENCH" \
  || { echo "[build] FAILED" >&2;
       if [ "${REVERT_HEADER}" = 1 ]; then
         sed -i -E "s#( *auto const floor  *= *).*;#\1${DEFAULT_EXPR};#" "${HDR}"
         sed -i -E "s#(inline constexpr bool molt_slow_growth_ablation)( *= *)(true|false);#\1\2false;#" "${HDR}"
         sed -i -E "s#(inline constexpr bool molt_slow_growth_ablation_64)( *= *)(true|false);#\1\2false;#" "${HDR}"
       fi; exit 1; }
echo "[build] OK (lib + benches reflect g = ${FACTOR})"

OUTI="${INS_LOGS}/${TAG}"
OUTS="${SCAN_LOGS}/${TAG}"
OUTL="${LOOK_LOGS}/${TAG}"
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
    local log="${OUTI}/${TAG}_insert_${tag}.log"
    echo "# $(date -Is) INSERT g=${FACTOR} ${tag} pct=10 I2 stream_windows=10 repeats=${REPEATS} (+1 warmup)" > "${log}"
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
    local log="${OUTS}/${TAG}_scan_${tag}.log"
    echo "# $(date -Is) SCAN g=${FACTOR} ${tag} pct=10 I2 r=0 windows=10" > "${log}"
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
      local log="${OUTL}/${TAG}_lookup_${tag}_${dr}_p50.log"
      echo "# $(date -Is) LOOKUP g=${FACTOR} ${tag} pct=50 I2 windows=50 slide from=base mix=mixed draw=${dr} mode=all repeats=${REPEATS}" > "${log}"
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
  sed -i -E "s#( *auto const floor  *= *).*;#\1${DEFAULT_EXPR};#" "${HDR}"
  sed -i -E "s#(inline constexpr bool molt_slow_growth_ablation)( *= *)(true|false);#\1\2false;#" "${HDR}"
  sed -i -E "s#(inline constexpr bool molt_slow_growth_ablation_64)( *= *)(true|false);#\1\2false;#" "${HDR}"
  echo "[cleanup] header growth factor restored to default g=2, slow_growth=false (git tree clean)"
  echo "[cleanup] NOTE: live libcugraph.so still reflects g=${FACTOR}; rebuild default before any paper run"
fi
echo "=== g=${FACTOR} (${TAG}) new-level growth-factor ablation done ==="
