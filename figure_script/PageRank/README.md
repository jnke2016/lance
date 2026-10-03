# PageRank

LANCE against the GPU dynamic graph systems that can run PageRank on the
structure itself, rather than on a CSR built from it.

Companion to `../scan/scan_after_insertion`, which measures the 1-hop
enumeration these iterations are built on. The container, the conda
environment, the edge list and the baselines are that README's; only what is
specific to PageRank is documented here.

| | |
|---|---|
| container | `$LANCE_CONTAINER` |
| conda env | `$LANCE_CONDA_ENV`, default `ppopp-dynamic-graph` |

---

## Paper figures produced here

### Figure 6. PageRank on a mutated structure, under I1 and I2

**Measures.** One PageRank per window, on the structure as the pipeline left
it, for each of the two arrival models. This is the first figure in the paper
that measures a consequence rather than the structure itself: Figures 1
through 5 ask what an insertion, a scan, a lookup and their variance cost, and
this one asks whether an algorithm can still run over what is left.

**The conversion is inside the number.** That is the point of the figure and
it is the survey's own rule, that the time for transforming data
representations is incorporated into the latency as a penalty. A baseline that
must flatten itself before it can iterate pays for that here, where in the
scan study it would not. The split is still reported, so the penalty is
visible rather than only folded in.

**Six baselines, not seven.** LPMA's only PageRank is a vendored copy of
nvgraph's over a host CSR, with no seam where different storage could be
substituted and no row offsets to retarget it onto. There is no LPMA row to
have, and the reasoning is in its own section below.

**Flags.**

```bash
./run_pagerank.sh --figure 6
```

which is `--scales "22 23 24 25 26 27" --pcts "0.1 1 10" --windows 10` run
once under I1 and once under I2.

**Plotted from.** `pr_Medges_per_s`, not `total_ms`. The stop constant has no
shared unit across these seven systems and each one keeps the constant its own
authors chose, so they do not run the same number of iterations and a total
compares different amounts of work. The rate divides by `live_edges * iters`,
which removes that difference, and it divides into `total_ms` rather than
`pr_ms`, so the conversion penalty is inside the plotted number rather than
sitting beside it. `iters` and `ref_iters` stay on every row, so a baseline
that converged early is visible rather than averaged in.

**One point per percentage, not one per window.** The bench emits a PageRank
after every window, so a cell is ten rows, and those ten are not comparable
with each other for the reason below. The x axis is the batch percentage and a
cell's point is its last window's row, where the whole percentage is in. The
intermediate rows stay in the log as the per-window trace.

**The same scales and the same ladder as Figure 3, deliberately.** Figure 3's
scan and this PageRank are both enumeration, one pass against fifty, so
putting them on identical graphs and identical mutation amounts is what lets
the two be read together. The 40 and 80 percent rungs are left off the preset
rather than removed from the script, because PageRank runs after *every*
window, so a cell costs windows times iterations and the ladder is cumulative
on one structure. `--pcts` still reaches them.

**What this protocol cannot separate.** The pipeline inserts and never
expires, so the graph grows as the ladder is walked and PageRank cost mixes
size with history. That is why the window index cannot be an axis: a later
window is both more mutated and larger, and nothing in the row says which of
the two moved the time. A point is comparable with the point at the same
percentage under the other arrival model, and with the other baselines at the
same percentage, and with nothing else. Separating size from history needs the
sliding window Figure 4 uses, and no PageRank bench has a deletion path:
`--lookup_history` is read by the lookup benches only.

**Relates to.** The survey's Figure 9, which is the same three analytics on
the same seven systems with the same conversion penalty, and GPMA's own
downstream experiment, which is where running the analytic on a graph that has
been churned rather than freshly built comes from.

**Ours.** The two arrival models, and `--pr_grain`, which is LANCE's own
ablation rather than anything either paper asks for.

---

## Reproducing it

Build the tree first. NOTE 2026-10-02: the runner used to compile its six
targets and no longer does. It measures what is on disk, so that a sweep
cannot quietly become a build:

```bash
cd dynamic_datastructure_baselines/LANCE
./build.sh libcugraph
```

Then:

```bash
cd figure_script/PageRank
export LANCE_CONTAINER=<your container>   # optional; overrides the default
./run_pagerank.sh                      # scales 24 and 25, the full ladder
./run_pagerank.sh --figure 6           # the figure this directory produces
./run_pagerank.sh --scales 24
./run_pagerank.sh --figure 6 --only MOLT --scales 24   # one baseline, one scale
./run_pagerank.sh --arrivals "I1 I2"   # the two named arrival models
./run_pagerank.sh --pcts "0.1 1 10"
./run_pagerank.sh --windows 5
./run_pagerank.sh --only MOLT
./run_pagerank.sh --verify             # add the untimed reference check
./run_pagerank.sh --graphs ../../real-world-datasets   # R-MAT, then every file
./run_pagerank.sh --graphs DIR --scales ""             # the datasets only
```

### Which GPU runs what

One baseline per device, so no grouping is needed and `--only` changes nothing
about the pinning. A baseline always lands on the same device whether it runs
alone or alongside the other five:

| device | baseline |
|---|---|
| 0 | `GPMA` |
| 1 | `CUSTINGER` |
| 2 | `GUNROCK` |
| 3 | `FAIMGRAPH` |
| 4 | `MOLT` |
| 5 | `HORNET` |

LPMA is absent for the reason given under Figure 6 below: its PageRank is a
host-CSR nvgraph copy and is not the same measurement.

The script is `../scan/scan_after_insertion/run_scan.sh` with PageRank in
place of the scan, and `collect.py` is that study's with `PAGERANK` in place of
`SCAN`. Same ladder, same windows, same one process per percentage, same GPU
pinning. Nothing in `results/` is written by hand.

---

## Real-world graphs need a caveat the cost studies do not

`--graphs DIR` runs one PageRank ladder per file in `DIR`. The base is the
whole file; the insertion batch is generated by sampling both endpoints in
proportion to degree, described in the scan study's README and in
`graph_source.h`.

That is enough for a cost comparison, because every baseline grows the same
graph by the same edges, and it is what the tables here report: total time, the
split between the index build and the iterations, and the cost per iteration.

**It is not enough to say anything about the ranks themselves.** A
degree-weighted pair joins two hubs with no regard for locality, so the
generated batch has the base's degree distribution but none of its clustering
or its assortativity. On a road network that is a qualitative change to the
graph, and PageRank's output is a function of the topology rather than only its
cost. A rank, an iteration count or a convergence rate measured on a grown
real-world graph is a statement about the base plus the generator, not about
the dataset. Read `--pcts 0.1` if that distinction matters to the claim, and
the untimed `--verify` check is unaffected either way: it compares against a
host reference running the same recurrence on the same grown graph.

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
- [x] Write the remaining five benches: LANCE, Hornet, faimGraph, GPMA,
      cuSTINGER. Each needs only `<baseline>_pagerank_bench.cu`; the CMake slot
      and the run script pick it up automatically. All six sources are now in
      `tests/benchmarks`; LPMA has none and will not.
- [x] Add `ConfigureBaselineBench(MOLT_PAGERANK_BENCH ...)` when LANCE's bench
      exists. It is unconditional in CMakeLists.txt, unlike the per-baseline
      slot, so it cannot be added before the source.
- [ ] A `--pr_history slide`, so Figure 6 can hold the live edge count fixed
      the way Figure 4 does and separate degradation from growth. Six benches
      need it; the deletion calls already exist in the deletion study.
- [ ] Switch cuSTINGER to its directed contribution operator.
- [ ] The host reference currently implements Gunrock's recurrence. Each
      remaining baseline stops on its own rule and holds its own thing in the
      rank array between iterations, so each needs its reference to match, or
      the study needs one recurrence imposed on all of them.
- [ ] Record `cuStinger/cuStingerAlg` wherever the baseline checkouts are
      documented. `dynamic_datastructure_baselines/clone.log` lists the seven
      that were fetched and no script that fetched them, so a fresh tree would
      silently miss it.
