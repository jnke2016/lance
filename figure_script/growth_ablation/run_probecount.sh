#!/usr/bin/env bash
# THROWAWAY probe-count profiling for the growth-factor lookup mechanism.
# For g in {1, 1.5, 2} it builds the count-instrumented lookup bench (+matching
# lib) and runs thread-mode lookups on 25-16 and ST, capturing PROBECOUNT
# (buckets/query, levels/query, full-bucket fraction) and PROFILE (level
# histogram). Timing here is MEANINGLESS (counters make every bucket read an
# atomic); the timing numbers come from the normal runs. Reverts everything and
# rebuilds the default lib at the end.
set -u
CONTAINER="${LANCE_CONTAINER:-nice_newton}"
CONDA_ENV="${LANCE_CONDA_ENV:-ppopp-dynamic-graph}"
GPU="${GPU:-3}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IPDPS="$(cd "${HERE}/../.." && pwd)"
CPP="${IPDPS}/dynamic_datastructure_baselines/LANCE/cpp"
BUILD="${CPP}/build"
HDR="${CPP}/include/cugraph/molt_graph.hpp"
BENCH="${CPP}/tests/benchmarks/molt_lookup_bench.cu"
DATA="$(cd "${IPDPS}/.." && pwd)/real-world-datasets"
OUT="${HERE}/_probecount"; mkdir -p "${OUT}"
I2="--stream_order bursty --stream_shape alternating --stream_hot 3 --batch_gamma 1.5"
LF="--inline_low_degree 1 --partition 1 --iceberg 1 --sector 1 --deep_levels 1 --rmm_pool --profile"

floor_expr() { case "$1" in
  1)   echo "static_cast<molt_unit_t>(1) * prev_buckets" ;;
  1.5) echo "(static_cast<molt_unit_t>(3) * prev_buckets) / static_cast<molt_unit_t>(2)" ;;
  2)   echo "static_cast<molt_unit_t>(2) * prev_buckets" ;;
esac; }

set_hdr() { # floor slow slow64
  sed -i -E "s#( *auto const floor  *= *).*;#\1$1;#" "${HDR}"
  sed -i -E "s#(inline constexpr bool molt_slow_growth_ablation)( *= *)(true|false);#\1\2$2;#" "${HDR}"
  sed -i -E "s#(inline constexpr bool molt_slow_growth_ablation_64)( *= *)(true|false);#\1\2$3;#" "${HDR}"
}

graph_args() { case "$1" in
  s25)         echo "--rmat_scale 25 --rmat_edge_factor 16" ;;
  soc-twitter) echo "--file ${DATA}/soc-twitter-2010.csv" ;;
esac; }

# turn the count toggle ON for the whole session
sed -i 's|^// #define MOLT_PROBE_COUNT 1|#define MOLT_PROBE_COUNT 1|' "${BENCH}"

for G in ${GLIST:-1 1.5 2}; do
  case "${G}" in 1) S=false; S64=true;; 1.5) S=true; S64=false;; *) S=false; S64=false;; esac
  echo "=== g=${G} (slow=${S} slow64=${S64}) build ==="
  set_hdr "$(floor_expr "${G}")" "${S}" "${S64}"
  docker exec "${CONTAINER}" bash -lc "source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV} && cd ${BUILD} && ninja cugraph MOLT_LOOKUP_BENCH" \
    > "${OUT}/_build_g${G/./p}.log" 2>&1 || { echo "build FAILED g=${G}"; break; }
  for ds in s25 soc-twitter; do
    for dr in edge vertex; do
      log="${OUT}/probecount_g${G/./p}_${ds}_${dr}.log"
      echo "# g=${G} ${ds} ${dr} thread-mode count run" > "${log}"
      docker exec -e CUDA_VISIBLE_DEVICES="${GPU}" "${CONTAINER}" bash -lc "
        source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
        cd ${BUILD}; export LD_PRELOAD=${BUILD}/libcugraph.so
        ./MOLT_LOOKUP_BENCH $(graph_args "${ds}") --pcts 50 --windows 50 --queries 1048576 \
          --lookup_mix mixed --lookup_draw ${dr} --lookup_from base --lookup_history slide \
          --lookup_mode thread ${I2} ${LF}" >> "${log}" 2>&1
      echo "[g=${G} ${ds} ${dr}] $(grep '^PROBECOUNT' "${log}" | tail -1)"
    done
  done
done

# revert: header to default g=2, bench instrumentation removed, default lib rebuilt
set_hdr "static_cast<molt_unit_t>(2) * prev_buckets" false false
git -C "${IPDPS}" checkout -- "${BENCH}" 2>/dev/null || sed -i 's|^#define MOLT_PROBE_COUNT 1|// #define MOLT_PROBE_COUNT 1|' "${BENCH}"
echo "=== rebuilding default lib+bench ==="
docker exec "${CONTAINER}" bash -lc "source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV} && cd ${BUILD} && ninja cugraph MOLT_LOOKUP_BENCH" \
  > "${OUT}/_rebuild_default.log" 2>&1 && echo "default rebuilt" || echo "default rebuild FAILED"
echo "=== probecount done ==="
