# PageRank

LANCE against the GPU dynamic graph systems that can run PageRank on the
structure itself, rather than on a CSR built from it.

Companion to `../scan/scan_after_insertion`, which measures the 1-hop
enumeration these iterations are built on. The container, the conda
environment, the edge list and the baselines are that README's; only what is
specific to PageRank is documented here.

| | |
|---|---|
| container | `lucid_burnell` |
| conda env | `ppopp-dynamic-graph` |

---

## Reproducing it

```bash
cd figure_script/PageRank
./run_pagerank.sh                      # scales 24 and 25, the full ladder
./run_pagerank.sh --scales 24
./run_pagerank.sh --pcts "0.1 1 10"
./run_pagerank.sh --windows 5
./run_pagerank.sh --only MOLT
./run_pagerank.sh --verify             # add the untimed reference check
```

The script is `../scan/scan_after_insertion/run_scan.sh` with PageRank in
place of the scan, and `collect.py` is that study's with `PAGERANK` in place of
`SCAN`. Same ladder, same windows, same one process per percentage, same GPU
pinning, one baseline per device. Nothing in `results/` is written by hand.

**Only the baselines that have a bench are run.** The study is being filled in
one at a time, and a ninja target with no source is a build failure rather than
a skipped cell, so the script reads which `*_pagerank_bench.cu` files exist and
derives its target list from that. Adding a baseline needs no change to the
script.

The iteration parameters are pinned for every baseline in one place at the top
of the script, currently damping 0.85, threshold 0.01 and at most 50
iterations, and they are written into each log's header. This matters more than
anything else in the harness: a structure that settles in fewer iterations is
not faster per iteration, so totals taken at different iteration counts are not
comparable. `collect.py` prints the per-iteration column for the same reason.

---

## Which baselines can be measured

| baseline | PageRank | reads |
|---|---|---|
| LANCE | `cpp/src/link_analysis/molt_pagerank.cuh` | its own structure, push and pull |
| Hornet | `hornetsnest/src/Static/PageRank` | its own structure, via `forAllEdges` |
| faimGraph | `include/algorithms/PageRank.cuh` | its own paged adjacency |
| GPMA | `gpma_demo/gpma_pr.cuh` | its own `row_offset`/`keys`/`values` |
| cuSTINGER | `cuStingerAlg/src/static_page_rank/pr.cu` | its own structure, via the same operator design as Hornet |
| Gunrock | `gunrock/app/pr` | CSC and COO; **ported**, see below |
| LPMA | `include/pagerank.hxx` | a host CSR, and nothing else; excluded |

Five run natively, one is ported, one is dropped. The reasoning for the last
two is below, because in both cases the answer to "does it have PageRank" and
the answer to "can it be measured" differ.

---

## cuSTINGER: the algorithms are in a second repo

The vendored `cuStinger` repo contains no algorithm at all, which makes it look
as though PageRank has to be written from scratch. It does not: the authors put
every algorithm in a companion repo, `cuStinger/cuStingerAlg`, which
`clone.log` never fetched because only `cuStinger/cuStinger` was listed. It
holds `static_page_rank`, and the design is the one Hornet inherited, since
Hornet is the declared successor by the same authors. `StaticPageRank::Run`
drives per-vertex and per-edge operators, and the edge operator is the whole
algorithm:

    atomicAdd(pr->currPR + dst, pr->contri[src]);

It compiles at `sm_120a` under C++17 after three changes, all of them version
or dead-code issues rather than anything algorithmic. They are recorded as
baseline changes, each marked in place with the original lines preserved:

- **Dead CUB removed** from `src/static_page_rank/pr.cu` and
  `include/load_balance.cuh`. Neither names a CUB symbol; the only trace was a
  `CachingDeviceAllocator` that is declared and never referenced, and the load
  balancer's prefix sum and partition search are moderngpu's. They could not be
  left in place: the CUB they resolved to is cuStinger's vendored 1.8, which
  declares the same `cub::` namespace as the CCCL this build compiles against,
  so with both in one translation unit every entry point is ambiguous.
- **One real CUB use retargeted** in `include/operators.cuh`, which needs the
  `BlockRadixSort` that orders a block's vertices by degree inside the
  load-balanced edge kernel PageRank traverses through. It now takes that one
  block primitive from CCCL, the same way the Hornet target keeps its own
  bundled 1.8 off the include path.
- **moderngpu switched by include path only**, no edit. cuStinger's vendored
  copy still calls `__shfl_down`, removed in CUDA 9. Gunrock's copy in the same
  tree is already patched to `__shfl_down_sync` and has every header PageRank
  needs.

One behavioral change is still owed: `Run` calls the undirected contribution
operator, with the directed one commented out on the next line. The stream here
is directed, so the bench uses `addContribuitions`, which is already written.

---

## Gunrock: ported, and only in the push direction

Done, in `gunrock_pagerank_bench.cu`. It reproduces the original: against a
double-precision host reference running the same recurrence it agrees to
1.4e-5 at scale 18 and 4.1e-4 at scale 22, on the same iteration count. The
error is float accumulation and nothing else, since the push operator does one
atomic per edge into a float and an R-MAT hub absorbs millions of them.


Gunrock's PageRank is complete and maintained, but it picks its representation
at the call site, so no dispatch could ever hand it a dynamic graph. It is
worth porting anyway because **its default is push**, `pull(false)`, and every
piece of the push path maps onto what the dynamic graph already does:

- the per-edge operator is `atomicAdd(rank_next + dest, rank_curr[src])`, which
  needs a source and a destination and nothing else, so it copies verbatim into
  a `ParallelIterator` walk of the shape the scan bench already runs;
- the filter is not an edge operator at all. It is `BY_PASS` mode over a vertex
  list touching only `rank_curr`, `rank_next` and `degrees`, so it becomes a
  per-vertex kernel;
- degrees come from `GetNeighborListLength`, which the dynamic graph base
  already implements. It is `__device__` only while the degree lambda in
  `pr_problem.cuh` is `__host__ __device__`, so that lambda has to be narrowed;
- convergence is the filter's `bool` return feeding a frontier length, which
  becomes an atomic counter.

`--pull` stays unsupported. It runs `oprtr::NeighborReduce` over `graph.csc()`
with a segmented reduce-to-src, and there is neither a CSC nor a
segmented-reduce path for the dynamic graph. Since push is the default, the
ported version is still the configuration Gunrock ships.

---

## LPMA: excluded

Weaker than "CSR only". `include/pagerank.hxx` is a vendored copy of nvgraph's
own PageRank, written against `ValuedCsrGraph` and `Vector` with its own
setup and residual machinery, so there is no seam where different storage could
be substituted. Its only driver, `test_algos.cu`, reads an edge list from a
file and builds a host CSR; it names neither `rpma` nor `LPMA` anywhere.

The structure makes it worse. GPMA keeps `row_offset` as a member, which is
exactly why `gpma_pr.cuh` can be a CSR SpMV over the live arrays. RPMA holds
only `keys` and `values`, and row boundaries are `NBR_END` separators found by
walking the leaves, which is why the offsets have to be built on demand. A
row-driven SpMV has no bounds to read.

A native push PageRank is in fact cheap, because LPMA's keys pack both
endpoints, `src << 42 | dst << 20 | time`, so a flat pass over the key array
yields every edge with no offsets at all. That is rejected on principle: it
would be our implementation, not theirs, and the number would not be
comparable with the rest of the table.

What LPMA does provide is a precedent for the timing model. Its own analytics
test converts with `to_csr_rpma`, copies to the host, calls nvgraph, and
reports the conversion and the analytic as two separate times.

---

## Timing model

The scan study's split carries over: what the structure must build before the
algorithm can start is reported apart from the algorithm itself, so a structure
is never charged for a conversion inside an iteration, and never credited for
hiding one.

PageRank adds one thing scan did not have, iteration. Every baseline must be
pinned to the same iteration count, damping factor and convergence threshold,
or the totals compare different amounts of work. Fixing the iteration count
rather than the threshold is the safer default, since a threshold interacts
with each implementation's own residual definition.

---

## Open items

- [x] Pin damping, threshold and the iteration cap for every baseline, in
      `run_pagerank.sh`, and record them in each log header.
- [x] Port Gunrock's push PageRank to the dynamic graph.
- [x] Decide how ranks are verified. `--verify` compares the rank vector
      against a double-precision host reference built from the same edges, and
      `max_rel_err` is always reported so the figure is visible rather than
      hidden behind a verdict. The cheap always-on check is `ranked_V`, that
      every vertex came back with a finite positive rank.
- [ ] Write the remaining five benches: LANCE, Hornet, faimGraph, GPMA,
      cuSTINGER. Each needs only `<baseline>_pagerank_bench.cu`; the CMake slot
      and the run script pick it up automatically.
- [ ] Add `ConfigureBaselineBench(MOLT_PAGERANK_BENCH ...)` when LANCE's bench
      exists. It is unconditional in CMakeLists.txt, unlike the per-baseline
      slot, so it cannot be added before the source.
- [ ] Switch cuSTINGER to its directed contribution operator.
- [ ] The host reference currently implements Gunrock's recurrence. Each
      remaining baseline stops on its own rule and holds its own thing in the
      rank array between iterations, so each needs its reference to match, or
      the study needs one recurrence imposed on all of them.
- [ ] Record `cuStinger/cuStingerAlg` wherever the baseline checkouts are
      documented. `dynamic_datastructure_baselines/clone.log` lists the seven
      that were fetched and no script that fetched them, so a fresh tree would
      silently miss it.
