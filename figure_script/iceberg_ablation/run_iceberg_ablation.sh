#!/usr/bin/env bash
#
# ICEBERG (placement policy) ablation for LANCE.
#
# Unlike the row-slot study, iceberg is a RUNTIME flag (--iceberg 0|1), parsed
# in tests/benchmarks/bench_args.h, so NO rebuild and NO per-setting binary is
# needed: the same MOLT benches are run twice, once with each value.
#
# WHAT THE FLAG DOES (see molt_next_bucket / molt_level_slack in
#   dynamic_datastructure_baselines/LANCE/cpp/include/cugraph/molt_graph.hpp):
#   off : a full bucket falls back to its NEIGHBOUR, a forward cascade whose
#         cost at load a is ~1/(1-a); to keep that walk short every partition
#         level is sized with slack 2 (molt_level_slack -> 2), i.e. built
#         half-empty. Pays BYTES.
#   on  : biased two-choice placement (h1, h2, h2+1, ...), the Iceberg scheme
#         of Awad et al.; the fallback is an INDEPENDENT bucket at ~1 probe
#         regardless of load, so a level can run near full and is sized with
#         slack 1 (molt_level_slack -> 1), i.e. ~half the bucket bytes. Pays a
#         SECOND HASH. This is the paper/Overleaf default.
#
# Iceberg is MEANINGLESS without partition: molt_level_slack is reached only
# from the partitioned insert path, so --partition 1 is always on and toggling
# iceberg with partition off is byte-identical. The two designs are meant to be
# MEASURED AGAINST EACH OTHER on runtime AND footprint, and iceberg must be
# measured at slack 1 (near full); a half-empty level gives two-choice nothing
# to do.
#
# THE EXPERIMENT IS THE PAPER'S, restricted to one pct per op and two datasets:
#   insert = Figure 1 cell : MOLT_INSERTION_BENCH, --pct 10, 10 windows, I2
#            burst; emits STREAM lines (insert_ms + total_MiB per window) and a
#            final resident footprint. This is where iceberg's byte saving and
#            its placement cost both show up.
#   lookup = Figure 4 cell : MOLT_LOOKUP_BENCH, --pcts 50, --windows 50,
#            --lookup_history slide, --lookup_from base, --lookup_mix mixed,
#            draws {edge,vertex}, --lookup_mode all (thread/warp/level), I2
#            burst, 2^20 queries. Shows lookup is near-flat across the policy,
#            as in the row-slot study.
# Both append --profile so each run also emits the decoded level histogram and
# memory marks.
#
# DATASETS: synthetic R-MAT scale 25 (edge factor 16) and real-world
# soc-twitter-2010, the same pair the row-slot ablation uses.
#
# USAGE
#   ./run_iceberg_ablation.sh --iceberg 1                 # default (two-choice)
#   ./run_iceberg_ablation.sh --iceberg 0                 # cascade
#   ./run_iceberg_ablation.sh --iceberg 0 --only insert
#   ./run_iceberg_ablation.sh --iceberg 1 --gpu-insert 1 --gpu-lookup 2
#   LANCE_CONTAINER=foo LANCE_CONDA_ENV=bar ./run_iceberg_ablation.sh --iceberg 1
#
# Logs land beside the Overleaf logs, isolated in an iceberg_ablation/ice<0|1>/
# subfolder so the paper data is never touched:
#   .../Insertion/insertion_memory_and_runtime/logs/iceberg_ablation/ice<N>/
#   .../lookup/lookup_after_insertion/logs/iceberg_ablation/ice<N>/
set -u

ICE=""
ONLY=""              # insert | lookup | "" (both, in parallel)
GPU_INSERT=1
GPU_LOOKUP=2
# EQUAL-SLACK variant. By default the benches are MOLT_{INSERTION,LOOKUP}_BENCH
# and logs land under ice<N>/. With --bin-suffix _slack1 the runner uses the
# MOLT_*_BENCH_slack1 snapshots (built with molt_level_slack forced to 1 for
# BOTH placement schemes), and --tag _equalslack writes to ice<N>_equalslack/ so
# the default-slack ablation is never overwritten. The equal-slack build makes
# off and on provision the first level identically, isolating molt_next_bucket
# (cascade vs two-choice) from the provisioning difference.
BIN_SUFFIX=""
TAG=""
# Insertion totals on R-MAT are ~40 ms over ten windows, short enough that a
# one-time GPU clock ramp / driver warm-up on the FIRST process after an idle
# device adds several ms to window 0 and nothing after; a single cold run then
# reports a 20% difference that vanishes on the second. Each repeat is a fresh
# docker exec (own CUDA context + RMM pool), so the fix is the harness's: one
# discarded warm-up, then REPEATS measured runs, keep the MIN by summed
# insert_ms. Only that best run's log is kept in the dir.
REPEATS=5

CONTAINER="${LANCE_CONTAINER:-lucid_burnell}"
CONDA_ENV="${LANCE_CONDA_ENV:-ppopp-dynamic-graph}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${HERE}/.." && pwd)"                       # IPDPS/figure_script
IPDPS="$(cd "${ROOT}/.." && pwd)"                      # IPDPS
BUILD="${IPDPS}/dynamic_datastructure_baselines/LANCE/cpp/build"
DATA="$(cd "${IPDPS}/.." && pwd)/real-world-datasets"
INS_LOGS="${ROOT}/Insertion/insertion_memory_and_runtime/logs/iceberg_ablation"
LOOK_LOGS="${ROOT}/lookup/lookup_after_insertion/logs/iceberg_ablation"

while [ $# -gt 0 ]; do case "$1" in
  --iceberg)    ICE="$2"; shift 2;;
  --only)       ONLY="$2"; shift 2;;
  --gpu-insert) GPU_INSERT="$2"; shift 2;;
  --gpu-lookup) GPU_LOOKUP="$2"; shift 2;;
  --bin-suffix) BIN_SUFFIX="$2"; shift 2;;
  --tag)        TAG="$2"; shift 2;;
  *) echo "unknown argument: $1" >&2; exit 2;;
esac; done
case "${ICE}" in 0|1) ;; *) echo "need --iceberg 0 or 1" >&2; exit 2;; esac

# I2 burst arrival, byte-for-byte the paper's.
I2="--stream_order bursty --stream_shape alternating --stream_hot 3 --batch_gamma 1.5"
# Per-op LANCE flags. partition is always on (iceberg is a no-op without it);
# the swept --iceberg ${ICE} is the only thing that changes between runs.
INS_LF="--inline_low_degree 1 --partition 1 --iceberg ${ICE} --sector 1 --deep_levels 1 --rmm_pool --profile"
LOOK_LF="--inline_low_degree 1 --partition 1 --iceberg ${ICE} --sector 1 --deep_levels 1 --rmm_pool --lookup_mode all --profile"

INS_BIN="MOLT_INSERTION_BENCH${BIN_SUFFIX}"
LOOK_BIN="MOLT_LOOKUP_BENCH${BIN_SUFFIX}"
# The slack value lives in the INSERT path compiled into libcugraph.so, so the
# equal-slack variant must preload the matching library (libcugraph_slack1.so),
# not just a different bench. Default (empty suffix) preloads libcugraph.so.
LIB="libcugraph${BIN_SUFFIX}.so"
OUTI="${INS_LOGS}/ice${ICE}${TAG}"
OUTL="${LOOK_LOGS}/ice${ICE}${TAG}"
mkdir -p "${OUTI}" "${OUTL}"

# tag -> graph args. R-MAT scale 25 at edge factor 16, and the real-world file.
graph_args() {
  case "$1" in
    s25)         echo "--rmat_scale 25 --rmat_edge_factor 16" ;;
    soc-twitter) echo "--file ${DATA}/soc-twitter-2010.csv" ;;
    *) echo "unknown dataset tag: $1" >&2; exit 2 ;;
  esac
}

# One insertion run (fresh process) to stdout; caller redirects.
insert_once() {
  local ga="$1"
  docker exec -e CUDA_VISIBLE_DEVICES="${GPU_INSERT}" "${CONTAINER}" bash -lc "
    source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
    cd ${BUILD}; export LD_PRELOAD=${BUILD}/libcugraph.so
    ./${INS_BIN} ${ga} --pct 10 --stream_windows 10 ${I2} ${INS_LF}" 2>&1
}

run_insert() {
  for tag in s25 soc-twitter; do
    local ga; ga="$(graph_args "${tag}")"
    local log="${OUTI}/ice${ICE}_insert_${tag}_p10.log"
    local best_sum="" best_tmp="" tmp sum
    insert_once "${ga}" >/dev/null 2>&1           # discarded warm-up (clock ramp)
    for r in $(seq 1 "${REPEATS}"); do
      tmp="$(mktemp)"
      insert_once "${ga}" > "${tmp}" 2>&1
      sum="$(grep '^STREAM' "${tmp}" | sed -E 's/.*insert_ms=([0-9.]+).*/\1/' | awk '{s+=$1} END{printf "%.3f", s+0}')"
      echo "[insert] ${tag} ice=${ICE} rep=${r} sum_insert_ms=${sum}"
      if [ -n "${sum}" ] && { [ -z "${best_sum}" ] || awk -v a="${sum}" -v b="${best_sum}" 'BEGIN{exit !(a<b)}'; }; then
        best_sum="${sum}"; [ -n "${best_tmp}" ] && rm -f "${best_tmp}"; best_tmp="${tmp}"
      else
        rm -f "${tmp}"
      fi
    done
    {
      echo "# $(date -Is) INSERT iceberg=${ICE} ${tag} pct=10 I2 windows=10 bin=MOLT_INSERTION_BENCH"
      echo "# best-of-${REPEATS} (warm-up discarded); kept run sum_insert_ms=${best_sum}"
      cat "${best_tmp}"
      echo "# insert=$(grep -c '^INSERT' "${best_tmp}") stream=$(grep -c '^STREAM' "${best_tmp}") profile=$(grep -c '^PROFILE' "${best_tmp}")"
    } > "${log}"
    rm -f "${best_tmp}"
    echo "[insert] ${tag} -> ${log}  (MIN sum_insert_ms=${best_sum})"
  done
}

run_lookup() {
  # Discarded warm-up (GPU clock ramp) on a small graph, so the first measured
  # window of the first dataset is not cold.
  docker exec -e CUDA_VISIBLE_DEVICES="${GPU_LOOKUP}" "${CONTAINER}" bash -lc "
    source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
    cd ${BUILD}; export LD_PRELOAD=${BUILD}/libcugraph.so
    ./MOLT_LOOKUP_BENCH --rmat_scale 20 --rmat_edge_factor 16 --pcts 50 --windows 5 --queries 1048576 \
      --lookup_mix mixed --lookup_draw edge --lookup_from base --lookup_history slide \
      ${I2} ${LOOK_LF}" >/dev/null 2>&1
  for tag in s25 soc-twitter; do
    local ga; ga="$(graph_args "${tag}")"
    for dr in edge vertex; do
      local log="${OUTL}/ice${ICE}_lookup_${tag}_${dr}_p50.log"
      echo "# $(date -Is) LOOKUP iceberg=${ICE} ${tag} pct=50 I2 windows=50 slide from=base mix=mixed draw=${dr} mode=all bin=MOLT_LOOKUP_BENCH repeats=${REPEATS}" > "${log}"
      # REPEATS runs appended; the aggregator keys on window index and takes the
      # min ns_per_query across all lines, i.e. across the three modes AND the
      # repeats, so single-run jitter cannot inflate a window.
      for r in $(seq 1 "${REPEATS}"); do
        docker exec -e CUDA_VISIBLE_DEVICES="${GPU_LOOKUP}" "${CONTAINER}" bash -lc "
          source /opt/conda/etc/profile.d/conda.sh && conda activate ${CONDA_ENV}
          cd ${BUILD}; export LD_PRELOAD=${BUILD}/libcugraph.so
          ./MOLT_LOOKUP_BENCH ${ga} --pcts 50 --windows 50 --queries 1048576 \
            --lookup_mix mixed --lookup_draw ${dr} --lookup_from base --lookup_history slide \
            ${I2} ${LOOK_LF}" >> "${log}" 2>&1
      done
      echo "# lookup=$(grep -c '^LOOKUP' "${log}") profile=$(grep -c '^PROFILE' "${log}")" >> "${log}"
      echo "[lookup] ${tag} ${dr} -> ${log}  (${REPEATS} repeats)"
    done
  done
}

case "${ONLY}" in
  insert) run_insert ;;
  lookup) run_lookup ;;
  *)      run_insert & run_lookup & wait ;;
esac
echo "=== iceberg=${ICE} ablation done ==="
