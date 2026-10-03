# Total triangle count

LANCE against the GPU dynamic graph systems that can count the triangles of the
structure itself, rather than of a CSR built from it.

Companion to `../PageRank`, which measures the iterative analytic, and to
`../scan/scan_after_insertion`, which measures the 1-hop enumeration both are
built on. The container, the conda environment, the edge list, the ladder and
the GPU pinning are those READMEs'; only what is specific to triangle counting
is documented here.

| | |
|---|---|
| container | `$LANCE_CONTAINER` |
| conda env | `$LANCE_CONDA_ENV` |

---

## Reproducing it

Build the tree first. NOTE 2026-10-02: the runner used to compile its targets
and no longer does. It measures what is on disk, so that a sweep cannot
quietly become a build:

```bash
cd dynamic_datastructure_baselines/LANCE
./build.sh libcugraph
```

Then:

```bash
cd figure_script/triangle_count
export LANCE_CONTAINER=<your container>   # optional; overrides the default
./run_triangle_count.sh                      # scales 24 and 25, the full ladder
./run_triangle_count.sh --scales 24
./run_triangle_count.sh --pcts "0.1 1 10"
./run_triangle_count.sh --windows 5
./run_triangle_count.sh --only MOLT
./run_triangle_count.sh --only MOLT --scales 24   # one baseline, one scale
./run_triangle_count.sh --verify             # check every count against a host count
./run_triangle_count.sh --graphs ../../real-world-datasets
./run_triangle_count.sh --graphs DIR --scales ""           # the datasets only
```

### Which GPU runs what

One baseline per device, so no grouping is needed and `--only` changes nothing
about the pinning: `CUSTINGER` is always on device 1 and `MOLT` always on
device 4, whether either runs alone or both run together.

The script is `../PageRank/run_pagerank.sh` with the triangle count in place of
PageRank, and `collect.py` is that study's with `TRIANGLE` in place of
`PAGERANK`. Same ladder, same windows, same one process per percentage, same
one baseline per device. Nothing in `results/` is written by hand.

---

## This is the easiest study to check and the least forgiving

PageRank compares float vectors and has to choose a tolerance; `max_rel_err` is
reported there precisely because it is never zero. A triangle count is **one
integer**. Two implementations agree exactly or one of them is wrong, so `ok`
is an equality, and `collect.py` throws any row with `ok=0` out of every timing
table and lists it separately. A structure must never appear fast because it
missed triangles.

That bluntness has already paid for itself. Running this ladder with `--verify`
is what exposed a silent lookup bug in LANCE's overflow region: an in-place
append bounded incoming keys by the tail leaf's *minimum* rather than its
*maximum*, which left the leaf as two sorted runs. That is invisible while the
overflow is one leaf, because a scan reads every overflow leaf unconditionally.
The moment the region grew a second leaf, the repack — a two-way merge that
requires its input sorted — emitted unsorted leaves, `molt_build_ov` labelled
each with slot 0 as if it were that leaf's minimum, and the sibling key ranges
overlapped. Every key sitting in an earlier leaf above a later leaf's separator
became unreachable by *lookup* while remaining reachable by *scan*. The degree
sums, the host edge count and the enumeration all agreed exactly; only the
triangle count disagreed. The fix is the `ov_max` bound in
`molt_insert_apply.cuh` with `molt_leaf_max_live` in `molt_probe.cuh`; after it
the full ladder is 150/150 exact.

A second check runs for free and runs always. The count is a property of the
graph rather than of a formulation, so **every baseline on the same graph, the
same percentage and the same window must return the same integer**, whether or
not `--verify` was on. `collect.py` tabulates that comparison, so a cell too
large for the host reference is still cross-checked.

---

## Which baselines can be measured

Two. The table below is the honest version of the audit, restricted to what
this study actually needs, and the sections after it work through each `no` one
at a time with the file and line.

| baseline | dynamic total triangle count | what exists instead |
|---|---|---|
| LANCE | **yes**, `cpp/src/prims/molt_count_triplet_...by_e.cuh` | DODG as a predicate over the live structure |
| cuSTINGER | **yes**, `cuStingerAlg/src/static_triangle_counting/cct.cu` | full recount per window; a streaming delta also exists, see below |
| Hornet | no | a triangle remnant inside k-truss whose delta kernel is commented out |
| faimGraph | no | a static total that needs the adjacency re-sorted first |
| sortledton | no | a local clustering coefficient that discards the total; CPU |
| LPMA | no | a CSR-bound `TrianglesCount` that is never instantiated |
| Gunrock | no | a TC app hard-wired to `graph::HAS_CSR` |
| GPMA | no | nothing; no triangle code at all |

---

## LANCE: the orientation is a predicate, not a graph

This is the claim the study exists to test. A triangle count needs each
triangle discovered once rather than six times, and the standard way to get
that is to **materialise** a degree-ordered directed graph (a DODG) and
intersect along it. For a dynamic structure that means rebuilding the
orientation after every window, forever.

LANCE does not build one. The degree ordering is evaluated inline during the
walk as a two-gate predicate on `(degree, id)`, which yields exactly one
discovery per triangle, so **the divisor is 1** and `index_ms` holds only a
bucket work list. That is the asymmetry the `two phases` table in `results/` is
for: a baseline that needs a materialised orientation or a re-sorted adjacency
pays for it in `index_ms` once per window, and only `total_ms` is comparable
between the two.

`--tc_lookup all` emits one row per lookup mode — `warp_per_query`,
`thread_per_query`, `level_per_thread` — because which wins depends on the
degree distribution. The three disagree about which lanes probe, so their
agreement is itself a weak check on the walk, which is why `collect.py` keys on
the note and keeps all three rather than letting the last one win.

---

## cuSTINGER: the algorithms are in a second repo, and it has *both* counts

As with PageRank, the vendored `cuStinger` checkout holds no algorithm at all.
Every algorithm is in the companion repo `cuStinger/cuStingerAlg`, which
`clone.log` never fetched. It holds two triangle counters, and the distinction
matters enough to state plainly.

**`static_triangle_counting/cct.cu` is what this study wires up.**
`callDeviceAllTriangles` recounts the whole graph, which is exactly what LANCE
does per window, so the two are comparable. Three things had to be reconciled:

- **The divisor is 6.** `devicecuStingerAllTriangles` walks *every* neighbour of
  every vertex — the `if (dest<src) continue` that would halve it is commented
  out — and adds `|N(src) ∩ N(dest)|` to `outPutTriangles[src]`. Summed over
  vertices that is a sum over all directed edges, and a triangle has three
  edges seen from both ends. cuStingerAlg's own test prints the undivided sum;
  the bench divides, because `tc_report.h` requires `triangles` to be the count.
- **The count needs sorted adjacency,** because `singleIntersection` is a merge.
  The other cuStinger benches here call `edgeInsertions`, which appends at
  `d_utilized[src]` and leaves the list unordered — harmless for a scan or for
  PageRank, fatal here. This bench calls `sortDeviceBUD` on the batch and then
  `edgeInsertionsSorted`, which merges the sorted batch into the sorted
  adjacency via `mergeYintoX` and so preserves the order. Both land in
  **`insert_ms`** and so outside `total_ms`; the timing model section below
  gives the rule and says which way it biases the comparison.
- **The tuning is swept, not assumed, and the defaults are the sweep's
  winner.** `cct.cpp` does not fix a configuration: it runs
  `arrayBlockSize[]={32,64,96,128,192,256}` against
  `arrayThreadPerIntersection[]={1,2,4,8,16,32}` and reports the *minimum* of
  the 36. Quoting any single point therefore understates cuStinger, and since
  LANCE is reported at its own best of three lookup modes, fairness requires
  the same treatment here. All 36 were run at R-MAT scale 18, edge factor 16:
  `blockdim=128`, `tpi=1` won at **1428 ms**, against **1548 ms** for the
  `256/32` corner its authors left uncommented — 7.7% apart. Those are now the
  defaults in `bench_args.h`. **All 36 returned an identical count**
  (85,829,214), which is a strong check in its own right: the `tpi` →
  `shifter` → `nbl` mapping is right across their whole declared space and the
  answer does not depend on the work decomposition anywhere in it. Two
  properties worth carrying forward — `blockdim` dominates and small values are
  severe (`32` is 5.8× off the best), and `tpi`'s optimum *flips* with
  `blockdim`, falling monotonically up to `blockdim=128` but turning U-shaped
  with a minimum at `tpi=8` for 192 and 256. `blocks` was *not* swept; it stays
  at `cct.cpp`'s only live value of 16000, with `--tc_cus_blocks` added to
  reach the 64000 its authors left commented beside it.
- **No host-side deduplication,** because the structure does it: both insertion
  paths scan `d_adj[src]` for `dst` before claiming a slot, and
  `deviceRemoveInsertedDuplicates` retracts the extra slots when two threads of
  one batch insert the same edge. The graph stays simple, which is the condition
  under which the divisor is exact and the host reference comparable.

**`streaming_triangle_counting/cct_upd.cu` is deliberately not measured**, and
this is the one genuine incremental triangle counter in any baseline in the
project, so the reason is worth stating rather than assuming.
`callDeviceNewTriangles` takes a `BatchUpdate` and adjusts the per-vertex counts
by the batch's delta; all three delta kernels really launch (`cct_upd.cu:426`,
`433`, `439`), inserts `atomicAdd` and deletions `atomicSub`, and the intended
workflow is visible in its own test — `sortDeviceBUD`, `edgeInsertionsSorted`,
`callDeviceNewTriangles` (`tests/cct_upd.cpp:395`, `398`, `403`). It is not used
here because:

1. **A delta cannot be checked on its own.** It is only a count once every
   preceding delta in the chain is also correct, so a wrong window is
   indistinguishable from a wrong predecessor. A full recount is comparable to a
   reference window by window — which is the check that found the LANCE bug
   above, and the reason this study is worth running at all.
2. **It answers a different question than LANCE does.** LANCE recomputes an
   exact total per window. A delta against a maintained running total is a
   different algorithm with a different cost model, and putting the two in one
   column would be the same error as comparing `pr_ms` across baselines that
   stop on different rules.

It is also not declared in `cct.hpp` — only the test forward-declares it — and
its own build expects an `externals/cuStinger` submodule that is not in the
tree. Those are surmountable; the two reasons above are the decision.

---

## What had to be changed in the baseline checkouts, and why

Four files outside this study's own code were edited. Each carries a
`NOTE: MODIFIED FROM THE ORIGINAL` block with the original preserved beside it,
following the convention already present in those files. Two are upstream bugs
rather than adaptations, and a reviewer asking "was it patched until it agreed?"
is entitled to see how each was found.

**`cuStinger/src/cuStingerInsertions.cu` — `markDuplicates` never writes the
last element of a mask it then reads.** The guard is `tid < batchsize-1`,
because an entry is marked by comparing it with the one above it, so
`indDuplicate[batchsize-1]` is left uninitialised. Both `intersectCount` and
`mergeYintoX` read it as a mask: a stale non-zero byte makes the final batch
edge skipped by the merge yet never counted in `vNumDuplicates`, so `increment`
is one too high and `getUsed()` ends up pointing at a slot that was never
written. The symptom was an illegal memory access on the *second* window, and it
appeared to depend on `--verify` only because the host reference's allocations
shift the heap. It was localised by an audit kernel (`--tc_cus_audit`) which
printed the offending vertex and slot directly: `v=16128 k=17 dst[k]=-1
used=18 max=25`. Fixed by zeroing that entry.

**`cuStingerAlg/include/static_triangle_counting/cct.hpp` — `triangle_t` was
`int32_t` and the accumulator is six times the count.** This is not
precautionary: at scale 22 the undivided sum is 12,797,817,582, already six
times past the int32 ceiling, and at scale 24 it is 6.2e10. Overflow is
*silent* — the reduction sums per-vertex values, so a wrapped entry yields a
plausible wrong total, and on an R-MAT degree distribution a single hub's entry
overflows long before an evenly-spread total would. Widened to `int64_t`.
`cuStingerAlg/src/static_triangle_counting/cct.cu` follows, because
`intersectPath` declared its accumulator `int*` while its only caller passes a
`triangle_t` by address. One cost to record: `__shared__ triangle_t
s_triangles[1024]` goes from 4 KiB to 8 KiB, taking the per-block total to
12 KiB, which lowers occupancy. The overflow fix is therefore not free, and
that is a bias *against* cuStinger.

**`cuStinger/src/update.cpp` — a three-byte arena shortfall** in
`BatchUpdateData`'s constructor. A real bug, but not the cause of the crash
above.

Removing the stray `printf` in `sortDeviceBUD` was tried and **reverted**: it is
harmless to the pipeline, which reads only lines beginning `TRIANGLE`, and is
not worth a competing edit in a file under concurrent work.

---

## Hornet: the delta kernel is commented out

Hornet is the declared successor to cuSTINGER by the same authors, so the
triangle code might be expected to have come across. It did not, in the only
form that matters.

What is left is a remnant *inside k-truss*, not a triangle-counting app:
`callDeviceDifferenceTriangles` in `hornetsnest/src/Static/KTruss/KTrussSupport.cu`.
Its three-triangle case, `deviceBUThreeTriangles`, is **commented out** at lines
803–805. That is a correctness hole rather than a build problem: the function
runs and returns a number that is missing a whole class of triangles. It also
calls `deleteEdgeBatch`, which appears in the tree only as a *caller*
(`KTruss.cu:156` and `:249`) and is defined nowhere.

Reaching a trustworthy total from here means writing the missing kernel and the
missing deletion entry point. That is our implementation of Hornet's algorithm,
not Hornet's, so the number would not be comparable with the rest of the table —
the same principle on which LPMA's PageRank was rejected in the other study.

---

## faimGraph: a static total that needs a re-sort, and no streaming form

faimGraph does have a real total: `include/algorithms/STC.cuh:461`, with
`global_TC_count=true` and a divisor of 3. It is a static recount over the paged
adjacency with no incremental form.

The obstacle is not the count, it is its precondition. The intersection requires
sorted adjacency and faimGraph's insertion does not maintain it, so a correct
total needs `sortAdjacency` over the whole graph after **every** batch.

That makes faimGraph the clean illustration of the timing rule above, and the
opposite case to cuStinger. Its sort is a **separate call after the insertion**,
so it is a post-insertion step and would be charged to `index_ms` and appear in
`total_ms` in full — a full-graph sort per window, which is a legitimate and
rather unflattering measurement to publish. cuStinger's equivalent work is not
charged only because it is fused into the insertion and cannot be separated by
any single call, not because this study treats keeping-order as free.

It is the baseline's own code, so it is the honest candidate for a third column
— and it is now wired up as `faimgraph_tc_bench.cu`.

**The measurement vindicates the timing rule, and it is the strongest argument
against the rule's leniency toward cuStinger.** At scale 18, pct 1, window 0,
all three systems agree exactly on 83,482,374 triangles:

| system | `insert_ms` | `index_ms` | `tc_ms` | `total_ms` |
| ------ | ----------- | ----------- | ------- | ---------- |
| LANCE `thread` | 8.737 | 0.307 | 67.317 | **67.6** |
| cuStinger (tuned `128/1`) | 12.480 | 0.0 | 1428.2 | **1428.2** |
| faimGraph `balanced` | 13.184 | 22,670.282 | 1361.465 | **24,031.7** |

faimGraph's *intersection* is competitive — 1361 ms against cuStinger's tuned
1428 ms, slightly faster. Its **`sortAdjacency` costs 22.7 seconds**, which is
94.3% of its `total_ms` and **1,719× the insertion it follows**. Charged
honestly it lands 16.8× behind cuStinger and 355× behind LANCE. So the same
precondition that is invisible inside cuStinger's fused `edgeInsertionsSorted`
is ruinous the moment a structure exposes it as a separate call. This is now a
number rather than an argument, and it means the rule's treatment of cuStinger
is a genuine leniency, not a neutral choice.

Three implementation notes:

- **`global_TC_count=false`, and the reduction is ours in 64 bits.** With it
  true, `StaticTriangleCounting` runs a `thrust::inclusive_scan` over
  `uint32_t` and returns the last element as `uint32_t` — a 4.29e9 ceiling
  against 1.04e10 at scale 24, which would wrap silently. Passing false skips
  that scan and the per-vertex `d_triangles` array is reduced into a
  `uint64_t`. **No faimGraph file is modified.** The per-vertex entries remain
  `uint32_t`, so one hub carrying 4.29e9 triangles would still wrap, against a
  mean near 1.9e3 at scale 24.
- **The divisor is 3**, not cuStinger's 6, exposed as `--tc_fg_divisor` with
  `raw=` on every row so it is checkable rather than asserted.
- **`index_ms` is measured once per window and shared across variant rows**, so
  it repeats and must never be summed across them.

**Variant status.** `STC.h` ships four and `--tc_fg_variant` selects them, but
only `BALANCED` is usable:

- `BALANCED` — 1361 ms. The only variant that produces a competitive number.
- `NAIVE` — 124,448 ms, **91× slower** for an identical count, because it is
  one thread per vertex however long that vertex's page chain is. **Removed
  from the default list**; reachable only by asking for it by name.
- `WARPSIZED` — **unusable, confirmed at two scales.** It did not finish one
  count in over 600 s at scale 18, nor in 1200 s at scale 17, a graph a quarter
  the size where `BALANCED` answers in 655 ms. So this is not slowness that a
  smaller input relieves. Note it is also the one variant that does not clear
  `d_triangles` itself, which the bench compensates for with its own
  `cudaMemset`.
- `WARPSIZEDBALANCED` — **finishes fast and returns a WRONG count.** Run alone
  on its own GPU at scale 17 it answered in 1606 ms with **23,622,318**, where
  `BALANCED`, the host reference and cuStinger all say **37,619,935** — a 37%
  undercount, and the 1.59 ratio is not a divisor, so it is simply incorrect.
  This is the dangerous one rather than the merely useless one: run by itself
  it emits `ok=-1`, having nothing to disagree with, so a default run would
  publish a bad number silently. It was caught only by comparing against
  `BALANCED` by hand, which is why `all` no longer includes it.

Both warp kernels are driven exactly as faimGraph's own `src/algorithms/STC.cpp`
drives `BALANCED` — `sortAdjacency(ASCENDING)` at line 146, construct with the
variant at 155, call with `global_TC_count=false` at 159 — and the constructor
does store the variant and allocate the balanced arrays for it. `BALANCED` is
correct through that identical path, so these are upstream faults, not harness
faults. faimGraph's own driver only ever instantiates `BALANCED`, so
`WARPSIZEDBALANCED` was most likely never exercised by its authors. Fixing their
kernel would make the number ours rather than theirs, which is the line already
drawn for Hornet and LPMA.

**faimGraph is a one-variant column.** `BALANCED` is the only kernel that
produces a number. Measured points, both window 0 only:

| scale | `insert_ms` | `index_ms` | `tc_ms` | `total_ms` | triangles |
| ----- | ----------- | ---------- | ------- | ---------- | --------- |
| 17 | 17.174 | 8613.156 | 654.968 | **9268.1** | 37,619,935 |
| 18 | 13.184 | 22,670.282 | 1361.465 | **24,031.7** | 83,482,374 |

The sort is 93% of the total at scale 17 and 94% at 18, and it grows 2.6× for a
2× edge count — it is a whole-graph sort, so it tracks the graph rather than the
window. Neither ladder is complete.

---

## sortledton: the total is computed and then thrown away

sortledton's `LCC.cpp` computes a per-vertex local clustering coefficient, which
means it computes each vertex's triangle count and then **divides it away** into
a ratio; the total is never accumulated or returned. Recovering it means summing
the numerators before the division and applying a divisor of 6.

Two further facts make it a different study rather than a hard one: it is
**CPU/OpenMP**, so its row would not belong in a GPU timing table, and it
requires a sorted `SnapshotTransaction`, which is its own per-window cost.

---

## LPMA: CSR-bound and never instantiated

`TrianglesCount(const CsrGraph<IndexType>&, ...)` takes a host CSR by reference
and is never instantiated anywhere in the tree. This is the same situation as
LPMA's PageRank, and worse for the same structural reason: RPMA keeps only
`keys` and `values`, with row boundaries as `NBR_END` separators found by walking
the leaves, so there are no row offsets for a CSR-shaped algorithm to read.

LPMA's keys do pack both endpoints, `src << 42 | dst << 20 | time`, so a flat
pass over the key array yields every edge — but building a counter on that is
our algorithm rather than theirs, and the number would not be comparable.

---

## Gunrock: hard-wired to a static CSR

Gunrock's TC app is complete, but it picks its representation at the call site:
`examples/tc/test_tc.cu:43` fixes `graph::HAS_CSR`. No dispatch could hand it a
dynamic graph. Worse than with PageRank — where the push operator needed only a
source and a destination and so ported cleanly — TC needs an **ordered**
adjacency to intersect, and Gunrock's dynamic representation is an unordered
slab hash. There is no seam here and no cheap port.

---

## GPMA: nothing to start from

`gpma_demo` contains no triangle code of any kind. Unlike every other `no`
above, there is no partial implementation, no commented-out kernel and no
CSR-bound remnant to retarget.

---

## Timing model

The split carries over from the other two studies: whatever a structure must
build before the count can start is reported in `index_ms`, apart from the count
itself in `tc_ms`, and `total_ms` is their sum. A structure is never charged for
a conversion inside the count and never credited for hiding one outside the
timer.

**The rule, applied to every baseline: `total_ms` covers what a structure does
after its insertion has completed and before the count can answer, plus the
count. No baseline's insertion is in `total_ms`.**

This is the one judgement call in the harness, so here is the reasoning and the
direction of its bias.

Insertion is excluded because every baseline pays it whichever analytic runs;
it is the subject of the insertion studies, not of this one. `insert_ms` is
printed so the pipeline stays visible, but it is not part of `total_ms`.

LANCE has a post-insertion step and is charged for it. Once the window is in,
it builds a bucket work list before it can count, and that is its `index_ms`.
It is only a work list rather than a materialised orientation — the degree
ordering is a predicate evaluated inline — but it is rebuilt every window and
it is in the headline number.

cuStinger has no post-insertion step, so its `index_ms` is `0`, and that zero
is accurate rather than merely unreported. When `edgeInsertionsSorted` returns,
the adjacency is already in the form `singleIntersection` needs.

**Why the sort is not charged, even though it exists only for the count.** It
is not a step *after* insertion; it is inside it. `sortDeviceBUD` sorts the
**batch**, not the adjacency — it is a precondition of the merge, not a fixup
of the structure — and `edgeInsertionsSorted` then merges that sorted batch
into the sorted adjacency, which *is* the insertion. There is no adjacency sort
to charge instead: `cuStinger.hpp` declares no sort method, `iSortAll` is only
ever pointed at a flat batch CSR and never at the per-vertex `cusEdgeData`
arrays, and `cct.cu` sorts nothing. Once a plain append scrambles a list,
cuStinger cannot put it back, so order exists only if every insertion goes
through the merge.

Charging that insertion to the count would also charge it for the structure's
own bookkeeping, which is substantial and has nothing to do with triangles:
`deviceUpdatesSpace` rejects an already-present edge by **linearly scanning
`src`'s entire adjacency** (`cuStingerInsertions.cu:390`), spread over a
block's 32 threads but still O(degree) per edge, and not exploiting the
sortedness it just paid to maintain. The plain path pays the same scan in
`deviceUpdatesSweep1`.

**Which way this biases the result.** The merge is more expensive than a plain
append, and that surcharge is real and is incurred only because the count
demands sorted adjacency. Excluding it flatters cuStinger, so **cuStinger's
`total_ms` is a lower bound**. The opposite choice — charging the whole sorted
insertion — flatters LANCE by a larger margin, since it would hand the count
the entire insertion including that linear search.

Isolating just the surcharge is possible and is not done. It needs a second
pass: build the base, insert every window with `edgeInsertions` recording
per-window times, tear down, rebuild, then insert sorted and count, and take
`index_ms = (sort + merge insert) − plain insert`. The two insertions need not
be concurrent, so only one structure is ever resident and there is no memory
penalty; the price is one extra insertion pass of wall time. The windows are
deterministic and both paths apply the same existing-edge rejection, so the two
passes hold the same edge set and the subtraction is meaningful. It is listed
as an open item below.

`tc_Medges_per_s` is a throughput over the *input*, the same denominator the
scan study uses so the two read side by side. It deliberately undercounts the
real work by the intersection's inner walk, because there is no portable way to
count that across baselines.

---

## What has been measured so far

Both baselines agree *to the digit* at every window where both produced a row —
across two independently derived counting schemes, LANCE's inline DODG predicate
with divisor 1 against cuStinger's symmetric intersection with divisor 6. That
agreement, not the timing, is what makes the rest of the table worth reading.

cuStinger is quoted at its swept-best `128/1`, LANCE at its best of three lookup
modes, and both figures are `insert + index + count` so neither side is
advantaged by the timing rule:

| scale | cuStinger | LANCE | speedup | triangles (both) |
| ----- | --------- | ----- | ------- | ---------------- |
| 18 | 1443.8 ms | 77.9 ms (`level`) | **18.5×** | 85,829,214 |
| 22 | 139,273.6 ms | 2590.1 ms (`thread`) | **53.8×** | 2,153,910,547 |

**LANCE MUST BE RUN WITH `LANCE_FLAGS`.** `run_triangle_count.sh` defines it at
line 71 and passes it at line 202, matching `run_pagerank.sh`:

```
--inline_low_degree 1 --partition 1 --iceberg 1 --sector 1 --deep_levels 1 --rmm_pool
```

Invoking `MOLT_TC_BENCH` by hand without these runs with partition, iceberg and
the RMM pool **disabled**, which understates LANCE. Every row records the
configuration it used, so check the note for `partition=1 iceberg=1 rmm_pool=1`
before trusting a number. The cost of getting this wrong is uneven and that is
what makes it easy to miss: at scale 22 the defaults cost 11.5% on the count,
5.9× on `index_ms` and 12% on insertion, while at scale 18 the count is
unaffected (67.8 vs 67.3 ms) and only insertion moves, by 4.3×. A wrong-flag
run therefore looks entirely plausible at the smaller scale.

The margin roughly triples over a four-fold scale step, so cuStinger's
merge-path intersection degrades faster than LANCE's probe rather than trailing
by a constant factor. Supporting detail:

- **`index_ms` is immaterial**, which retires the question of whether LANCE
  should be charged for it. As a share of `total_ms` it is 0.45%→0.13% at scale
  18, ~0.1% at scale 22, and **0.0070%–0.0098% at scale 24**. Charging it or not
  moves the speedup in the fourth significant figure.
- **Including insertion changes nothing either.** At scale 22 the combined
  figure differs from the count alone by 0.1 percentage points, because
  cuStinger's ~200 ms insertion is noise against a ~136-second gap on the count.
  The result is robust to whichever timing rule is settled on.
- **LANCE's lookup mode crossover is real, and it moves within a single
  ladder.** At scale 18 `thread` wins window 0 (68.0 ms against `level`'s 71.4)
  and `level` wins every window after it (76.6 against 82.8 by window 3); at
  scale 22 `thread` wins all four decisively. Reporting one mode would
  misrepresent LANCE at scale 18, so running all three is load-bearing rather
  than merely thorough.
- **cuStinger does not reach scale 24.** It failed to finish a single window in
  five minutes, while LANCE completes 4 windows × 3 modes in 82 seconds. The
  per-window count at scale 22 is ~139 s against LANCE's ~2.7 s.
- **Setup is not the bottleneck**, measured rather than assumed: R-MAT
  generation, symmetrisation, CSR extraction and `initializeCuStinger` together
  take 6 s at scale 22. Everything else is the count.

Two honest limits on the above. The 36-config sweep was run only at scale 18;
at scale 22 the same default gave a smaller relative gain, which is weak
evidence the optimum shifts with scale, so a scale-22 sweep (~3 h at ~290 s per
configuration) is wanted before the 50.6× is final. And the scale-22 rows carry
`ok=-1`: the host reference is too slow there, so correctness at that size rests
on the cross-system agreement rather than on `tc::reference_host`.

---

## Open items

- [x] Decide static versus streaming for cuSTINGER. Static full recount per
      window, for the two reasons in the cuSTINGER section.
- [x] Decide where cuStinger's order maintenance is charged. `insert_ms`, so
      `total_ms` is the count alone; the timing model section gives the rule
      and states that this makes cuStinger's `total_ms` a lower bound.
- [ ] **Isolate the sorted-merge surcharge with a second insertion pass** and
      move it into `index_ms`, so cuStinger is charged for the part of its
      insertion that only the count requires without being charged for the
      insertion itself. The scheme is in the timing model section: one extra
      pass with `edgeInsertions`, no extra memory. This is the only remaining
      known asymmetry in the comparison, and until it is done the published
      figure understates cuStinger's cost.
- [x] Reconcile cuSTINGER's multiplicity. Divisor 6, applied in the bench.
- [x] Make every row record the tuning that produced it. It did not: the `cfg`
      buffer was 224 bytes while the fixed prose alone is 222, so `snprintf`
      silently truncated `blocks`/`blockdim`/`tpi`/`shifter` off the end and the
      note read `...lower bound; ; raw=...`. Buffers are now 448 and 576, and a
      row reads `blocks=16000 blockdim=128 tpi=1 shifter=0; ref=host`. Worth
      remembering that a truncated `snprintf` fails silently and the missing
      field looked like a formatting quirk rather than lost provenance.
- [x] Verify against a host reference under `--verify`, and cross-check the
      baselines against each other unconditionally.
- [x] Build and run `CUSTINGER_TC_BENCH`. Builds clean; exact against the host
      reference at scale 14 (6/6 windows) and scale 18 (4/4 at pct 1). Two
      upstream bugs had to be fixed first; see the baseline-changes section.
- [x] Confirm `edgeInsertionsSorted` keeps the adjacency sorted *in practice*
      across the whole ladder, not just by inspection of `mergeYintoX`. The
      `--tc_cus_audit` kernel checks sortedness, `dst` range, self-loops and
      `used > max` per vertex after every insertion and reports `clean` on every
      window once the `markDuplicates` bug was fixed.
- [ ] Sweep the tuning grid at scale 22 as well. The 36-config sweep that chose
      the `128/1` default was run at scale 18 only, and scale 22 showed a
      smaller relative gain from it. At ~290 s per configuration the full grid
      is ~3 h.
- [ ] Sweep `blocks`, now reachable via `--tc_cus_blocks`. `cct.cpp`'s live
      value is 16000 and its commented alternative is 64000; given `blockdim`
      turned out to span 5.8×, this is not safe to leave at a guess. Note that
      16000 is a *fixed* launch width that stops tracking the graph once the
      vertex count passes it, so the best value likely differs by scale.
- [ ] Re-measure scale 22 at `--windows 4` so its row is directly comparable to
      the scale 18 ladder. The current row used `--windows 2`, which doubles the
      window; it is sound against LANCE's `w=1` (same `cum_E`, same count) but
      is not the same window plan as the rest of the table.
- [ ] **Watch the sorted path's reallocation at the higher percentages.**
      `edgeInsertionsSorted` carries a `// TODO: Reallocation` and sets
      `requireAllocation=0` before calling `reAllocateMemoryAfterSweep1`, and
      unlike `edgeInsertions` it has no second sweep for the edges that failed
      to get space the first time — it goes straight to `deviceUpdatesMerge`.
      If a vertex runs out of room, edges may be dropped silently. This is the
      most likely way a cuStinger row goes wrong, it will show up as an
      undercount rather than a crash, and `--verify` is the only thing that
      would distinguish it from a correct answer.
- [x] `sortDeviceBUD` carries a stray `printf("batchsize %d\n", ...)` that
      fires once per window. Removing it was tried and reverted; it is harmless
      because `collect.py` reads only lines beginning `TRIANGLE`.
- [x] Sweep cuStingerAlg's tuning grid rather than taking its largest corner.
      All 36 run at scale 18; `blockdim=128`, `tpi=1` won and is now the
      default. See the cuSTINGER section for the grid's two surprises.
- [x] Decide whether faimGraph joins as a third column, which means accepting a
      full-graph `sortAdjacency` per window in its `index_ms`. It does:
      `faimgraph_tc_bench.cu`, exact against the host reference at scale 12 and
      against the LANCE/cuStinger rows at scale 18. The sort is 22.7 s, 94.3%
      of its total, which is the point of including it.
- [ ] **Finish faimGraph's scale 18 ladder.** Only window 0 has rows; the run
      timed out because `NAIVE` and `WARPSIZED` consumed the budget. With
      `--tc_fg_variant balanced` the remaining three windows are cheap.
- [ ] **Explain `WARPSIZED`.** It did not finish one count in 600 s at scale 18,
      worse than `NAIVE`, and `WARPSIZEDBALANCED` was never reached. Either
      find the cause or record both as unusable, so the claim that faimGraph is
      a one-variant column is evidenced rather than assumed. Note `WARPSIZED`
      is also the one variant that does not clear `d_triangles` itself, which
      the bench compensates for with its own `cudaMemset`.
- [ ] Run `MOLT_INSERT_TEST` and `MOLT_PROBE_TEST` as a regression check on the
      `ov_max` fix. The ladder and the partition/iceberg matrix both pass, but
      the unit tests have not been re-run since the change.
- [ ] Record `cuStinger/cuStingerAlg` wherever the baseline checkouts are
      documented, as the PageRank README also asks.
