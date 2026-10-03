# Point lookup after insertion

LANCE against six GPU dynamic graph systems, measured as the time to answer
"is edge (u,v) present" on a structure that has just absorbed a batch.

Companion to `../../scan/scan_after_insertion`, which measures enumeration on
the same pipeline, and to `../../Insertion/insertion_memory_and_runtime`,
which measures the insertion itself. The environment, the container, the edge
list and the baselines are those READMEs'; read the scan one first for the
window plan, which this study reuses unchanged. Only what is specific to
lookup is documented here.

---

## Reproducing it

Build the tree first. NOTE 2026-10-02: the runner used to compile its seven
targets and no longer does. It measures what is on disk, so that a sweep
cannot quietly become a build:

```bash
cd dynamic_datastructure_baselines/LANCE
./build.sh libcugraph
```

Then:

```bash
cd figure_script/lookup/lookup_after_insertion
export LANCE_CONTAINER=<your container>   # optional; overrides the default
./run_lookup.sh                          # scales 24 and 25, the full grid
./run_lookup.sh --figure 4               # the figure this directory produces
./run_lookup.sh --scales 24
./run_lookup.sh --pcts "0.1 1 10"
./run_lookup.sh --mixes hits --draws edge
./run_lookup.sh --only MOLT
./run_lookup.sh --only "MOLT HORNET"     # two baselines, on a device each
./run_lookup.sh --queries 262144
./run_lookup.sh --history slide          # probe a churned structure
./run_lookup.sh --figure 4 --scales 24   # the figure, narrowed to one scale
./run_lookup.sh --graphs ../../../real-world-datasets   # R-MAT, then every file
./run_lookup.sh --graphs DIR --scales ""                # the datasets only
```

### Which GPU runs what

With no `--only` the sweep runs four groups at once, one group per device, and
the baselines inside a group run one after another so that no two of them ever
share a device. Gunrock is alone in its group because its slab pool is
allocated eagerly at 8 GiB:

| device | baselines |
|---|---|
| 0 | `MOLT` `HORNET` |
| 1 | `GPMA` `LPMA` |
| 2 | `CUSTINGER` `FAIMGRAPH` |
| 3 | `GUNROCK` |

`--only` overrides the grouping and spreads instead: the first named baseline
gets device 0, the second device 1, and so on, so `--only "MOLT HORNET"` runs
both at the same time rather than serialising them on device 0. A name that is
not in the table above is refused rather than silently skipped.

The script runs four GPU groups side by side,
writes one log per baseline, graph, percentage, mix and draw into `logs/`,
then calls `collect.py` to regenerate `results/`. Nothing in `results/` is
written by hand, and `collect.py` can be re-run on its own since it only
parses `logs/`.

`--graphs DIR` adds one run per file in `DIR` alongside the R-MAT ladder. A
file's base graph is the whole file and its insertion batch is generated from
that graph's own degree distribution, which is the same skew R-MAT's
second-seed batch carries; see the scan study's README and `graph_source.h`
for why the batch is generated rather than withheld. Query sets are unaffected
by the choice of graph, since both the hit and the miss draw are taken from
whatever the structure actually holds.

---

## Paper figures produced here

### Figure 4. Edge existence check on a mutated structure, under I1 and I2

**Measures** the time to answer "is edge (u,v) present", per query, on a
structure the pipeline has already churned. Plotted against the fraction of
the base that has been turned over, which is the window index, so the x axis
is history rather than size.

**Flags** `./run_lookup.sh --figure 4`, which expands to scales 22 through 27,
`--pcts 50`, `--windows 50`, `--mixes mixed`, `--froms base`,
`--draws "edge vertex"`, `--history slide`, and both arrival models I1 and I2.
The two models run one after the other, each getting all four device groups.

**Plotted from** `ns_per_query` on the `LOOKUP` rows, against the window
index, split by `draw`, with `live_E` read as the check that the size really
did hold.

**Relates to** the survey, PVLDB 18(3):599-612, Figures 8(a) and 8(b). Two
things are taken from it. The query is the edge existence check, which is its
Figure 8(a) and 8(b). And both of its draws are run: a pair drawn with equal
probability over the vertex set is its uniform workload, which is
`--draws vertex`, and a major drawn from the edge list is its skewed one,
where a vertex is reached in proportion to its degree, which is `--draws
edge`.

**Ours** is that the probe runs against a structure that has been mutated.
The survey states no such thing for its query experiments, and its update
experiments have no expiry at all. `--history slide` borrows the sliding
window from the GPMA paper, PVLDB 11(1):107-120, and uses it only to build
the state: every window expires a window's worth of the base before admitting
its arrivals, so over fifty windows at `--pcts 50` the base is turned over by
half in fifty equal steps of 1% while the live edge count never leaves the
base size. The last probe therefore sees a graph the same size as the first
that shares half its edges with it. Also ours is the 50/50 construction of the
query set, which the survey does not specify, and the two named arrival
models.

#### Why the query set is base and mixed rather than anything else

The answer to a query must not move with the x axis, or the figure measures
two things at once. That rules out both of the obvious alternatives.

A **batch** hit has an arrival ramp. At window 0 only a fiftieth of the batch
exists, so a batch-hit set answers mostly absent early and mostly present
late, and the hit fraction would ride the same axis as the history.

A **complete turnover** has no hit pool at all. At `--pcts 100` the expiry
plan takes every base edge, so no pair drawn from the base is present at every
window and a base hit cannot exist. Raising `--windows` does not rescue it:
the plan's total is the stream's total however it is cut. `query_init` says so
and exits rather than drawing from an empty set, and only when a base hit was
actually asked for, so `--froms batch` and `--mixes misses` keep working at a
complete turnover.

What is left with a constant answer at every window is a base hit, which is
present throughout because the plan never takes it, and a miss, which is
absent from the base and the whole batch and so absent throughout. `--pcts 50`
with `--froms base` and `--mixes mixed` is both of those in one set, half
each, and it leaves half the base unexpired as the pool the hit half is drawn
from.

#### The slide, and why two of the seven report it as one number

`update_ms` is the whole slide on every row. `insert_ms` and `delete_ms` are
its two halves where the system has two entry points, and `-1` where it has
one, with `fused` saying which case a row is. That is the same contract
`update_report.h` uses, so a row here and a row there can be read field for
field.

Only GPMA and LPMA fuse, and not by choice of ours. A PMA has no delete
function: deletion is an update whose value is the empty value, so arrivals
and expirations go into one key array, 1 beside the first half and the empty
value beside the second, and one call carries both. Nothing inside that call
separates them, so reporting an `insert_ms` for a PMA here would mean
inventing one. The other five have two entry points, so a slide costs two
passes and `update_ms` is their sum.

That asymmetry is a result about the designs rather than a limitation of this
harness, and it is the paper's own point about this one: "in the sliding
window models where the numbers of insertions and deletions are often equal,
the lazy deletions can be performed via marking the location as deleted
without triggering the density maintenance and recycling for new insertions".
Expire-then-admit, which the other five do, is the best a two-call API can
manage.

#### A free cross-check against Figure 2

`update_ms` on these rows comes from the identical protocol as
`../../update/update_sliding_window`, so at the same graph, the same `--pcts`
and the same `--windows` the two runners have to agree. They do not share a
cell as the presets stand, since Figure 2 runs `--pcts 100` at 5000, 500 and
50 windows; `./run_update.sh --pcts 50 --windows 50` creates one. A
disagreement there means one of the two runners is wrong.

#### Why the history matters, and why it needs a constant size

Everything a point query pays for in these seven designs is made by mutation:
probe depth and tombstones in the hashes, extra levels in LANCE, page chains
in faimGraph, reallocated blocks in Hornet, segment occupancy in the two
PMAs. Under the default, `--history insert`, the graph only grows, so a later
probe is both bigger and more churned and the two cannot be told apart. Under
`--history slide` the size is pinned, so the only thing left on the x axis is
what the structure has been through.

`live_E` on every row is the planned count, base plus arrivals so far minus
expirations so far. It is there to say what size the probe ran against. Each
baseline's own count of what it really removed, and a re-probe of every
expired edge, belong to the update study, `../../update/update_sliding_window`,
and are not repeated here.

#### Two things the protocol has to get right

A base hit is recorded as present at **every** window, which holds while
nothing is deleted and fails the moment an expiry runs. So the hit cells are
drawn only from the base edges the expiry plan never takes. The exclusion is
exact rather than a rejection loop, because `delete_init` records the base
positions it will take and `query_init` runs after it; see `graph_source.h`.

The arrivals cannot outnumber the base, because the expiry plan indexes its
permutation modulo the base size and a longer stream would expire the same
edge twice, dropping the live count instead of holding it. `--pcts 100` is the
largest this protocol admits, and each bench checks the stream against the
base size under `slide` and exits with both counts rather than producing rows
whose `live_E` quietly falls.

Two flags of the query set were reachable by the benches and never passed by
this runner, so every row measured before 2026-10-01 carries their defaults:
`--lookup_from`, whose default is `both`, and `--stream_shape` and
`--batch_gamma`, which the arrival models need. All three are passed now, at
their old defaults unless a figure or a flag changes them, and each is marked
with a `NOTE` in `run_lookup.sh` beside the line it replaced.

---

## Why this is not the scan study with a different kernel

A scan is one operation every structure supports the same way. A point query
is not. Two of these systems answer it with a bounded probe, two by descending
a sorted structure, and three only by walking a neighbour list, so the number
alone is not a comparison. Every row therefore carries a
`mechanism`, and the tables print it.

| mechanism | baselines | cost in the degree d |
|---|---|---|
| `probe` | LANCE, Gunrock | bounded, independent of d |
| `search` | GPMA, LPMA | a descent plus a scan of one segment |
| `scan` | Hornet, cuSTINGER, faimGraph | linear in d |

No baseline appears in more than one row. For Hornet and faimGraph that is
forced: neither ships a way to build an index without rebuilding the graph.
For cuSTINGER it is a choice, because it does ship one; see below.

### Whose code is being timed

Two of the seven ship a point query that answers the question. LPMA ships one
that does not answer it, for the reason set out below. The other four ship
nothing, so the kernel timed for them was written for this study, and that has
to travel with the numbers.

| baseline | what the timer brackets | whose code |
|---|---|---|
| LANCE | `molt_lookup_edges` | its own, one call returning a byte per query |
| faimGraph | `d_resolveQueries` | its own, `EdgeQuery.cuh` |
| LPMA | our kernel | LPMA's descent from `locate_leaf_kernel_mixed`, equality test added |
| GPMA | our kernel | replicates `locate_leaf_kernel` + `handle_del_mod`, write removed |
| Gunrock | our kernel | replicates `search_table`, context indexed per vertex |
| Hornet | our kernel | a linear scan of `neighbor_ptr()`; no original exists |
| cuSTINGER | our kernel | a linear scan of `getAdj()[v]->dst`; no original exists |

LPMA's, GPMA's and Gunrock's are their systems' own traversals, so the
mechanism is theirs even though the kernel is ours. Hornet's and cuSTINGER's
have no original to replicate, because neither ships anything that answers
whether an edge is present.

**That split is itself a result.** Two of seven answer the operation at all,
and only LANCE answers it as a single call whose return value is the answer.
For the remaining five, a reader should attribute the timing to the mechanism
rather than to an implementation the authors tuned.

**LANCE's probe is its own code**, `molt_lookup_edges` in `molt_probe.cuh`.

### Gunrock's lookup is harness code, because Gunrock has none

Gunrock's dynamic graph exposes `Allocate`, `InitHashTables`, `Release`,
`ExtendCapacity`, `InsertEdgesBatch`, `DeleteEdgesBatch`, `FromCsr`,
`BulkBuildFromCsr`, `ToCsr`, `GetNeighborsCount`, `GetEdgeSrcDest` and a
`ParallelIterator` that reaches a neighbour **by index**. `kernels/map/`
contains `insert.cuh`, `delete.cuh` and `helper.cuh`. There is no search
kernel anywhere in the Gunrock tree, so "is edge (u,v) present" has no entry
point and we wrote the traversal.

**It is SlabHash's own kernel, copied to the letter.** SlabHash ships the
recommended search, `GpuSlabHash::searchIndividual`, which launches
`search_table` (`concurrent_map/device/search_kernel.cuh:21`). That kernel
cannot be pointed at a Gunrock graph: it takes **one** `GpuSlabHashContext` by
value for the whole launch, while Gunrock holds `HashContextT*
d_hash_context`, one context per vertex. Our kernel is `search_table`'s body
verbatim, including the `if ((tid - laneId) >= num_queries) return;` guard, the
`SEARCH_NOT_FOUND` initialisation, one lane per query, and the
**unconditional** `searchKey` call. The only change is that the context is
loaded per warp rather than passed per launch.

Two details of `searchKey` dictate the rest and are worth recording, because
getting either wrong produces a plausible number that is meaningless. It runs
`while ((work_queue = __ballot_sync(0xFFFFFFFF, to_be_searched)))` and
broadcasts with `__shfl_sync` on a full mask, so **every** lane must enter it
and idle lanes pass `to_search = false`; guarding the call leaves the ballot
with non-participating threads. And it broadcasts only `src_bucket` and
`wanted_key` from the source lane, then reads through `getPointerFromBucket`
on each lane's own `this`, so lanes holding different per-vertex contexts
would probe the wrong table.

**The survey did the same thing, and said so.** *Towards Sufficient
GPU-accelerated Dynamic Graph Management* lists edge existence as its first
query primitive, `O(f(N(u)))`, and states in its evaluation setup: "Some DGM
systems (i.e., cuSTINGER) do not provide inherent support for the evaluated
analytic workloads, so we implement these algorithms on top of them by
ourselves." Its abstract likewise says it extends existing systems. So
supplying a missing primitive and declaring it is the published methodology
rather than a departure from it.

What the survey does **not** say is how it obtained Gunrock's edge-existence
numbers in particular, or whether it met the same per-vertex-context obstacle
described above. That gap is unresolved here and is worth stating in any
comparison against its figures.

**Gunrock needs a larger slab pool than it ships with, and the size is fixed
at compile time.** `SLABHASH_LOG_NUM_MEM_BLOCKS` is a template argument, so it
cannot be a flag the way `GUNROCK_LOAD_FACTOR` is, and `num_super_blocks`
cannot be raised instead because the slab address gives the super block index
only five bits. A pool that is too small does not slow a cell down, it stops
it: the window never completes and no further line appears. This study inserts
a window before every query batch, the same pipeline the insertion and scan
studies drive, so it meets the pool at exactly the same point they do.

So Gunrock runs on `GUNROCK_BIGPOOL_LOOKUP_BENCH`, the same source built with
`SLABHASH_LOG_NUM_MEM_BLOCKS=11` for an 8 GiB pool, at **every** scale rather
than only the large ones, so all of its rows come from one build. The size was
measured on the scan study rather than assumed; see
`../../scan/scan_after_insertion/README.md` for the table of what each pool
completes. The allocation is eager, so all 8 GiB appears in Gunrock's memory
on every cell, including the small ones that do not need it. That is accepted
because this study measures lookup time; `../../memory_footprint` is where
Gunrock's memory is measured.

**So Gunrock gets one warp per major, and its queries arrive sorted.** The
query set is sorted by major and run-length encoded into one segment per
vertex, and a warp takes a segment, looping over its queries in chunks of 32
with that vertex's context loaded once.

A warp per 32 sorted queries would be wrong, and wrong on only one of the two
draws, which is worth recording. Under `edge`-uniform the queries concentrate
on hubs, so sorted runs are long and a warp rarely spans more than one major.
Under `vertex`-uniform a million queries spread over 16.7M vertices leaves
almost every query with a distinct major, so a warp would span up to 32
different tables at once. A warp per segment handles a segment of one query
and a segment of ten thousand equally, and it is the shape Gunrock's own
`ToCsr` uses.

This is a concession Gunrock's API shape forces rather than a favour, but it
is still a concession: its queries arrive sorted and grouped, which no other
baseline receives, and LANCE answers them in the order they were drawn. The
sort and the encoding are preparation for a fixed query set, done once rather
than per window, so they sit outside `index_ms` as well.

### LPMA ships an edge query, and it does not answer this question

`update_rpma` takes an `edgequery` array and an `edgequery_flag` array beside
its update batch (`rpma.cuh:1797`) and hands both to
`locate_leaf_batch_mixed`. Inside `locate_leaf_kernel_mixed`, threads
`[0, update_size)` service updates and threads
`[update_size, update_size + edgequery_size)` service queries. A query thread
descends the levels and then does this (`rpma.cuh:424`):

```
if (key > block_key_ptrs[idx][lane + l]) { ++idx; lane = ...; }
else { edgequery_flag[i - update_size] = 1; break; }
```

`l` is the last live slot of the segment the descent reached, found by the
binary search just above. The flag is set when the key is **not greater** than
that slot, which tests whether the key falls inside the segment's range. It
never compares the key against the keys in the segment, so it answers "could
this segment hold the key" rather than "is this edge present", and it gives
the same answer for a key that is there and a key that is not.

**So the descent is LPMA's and the comparison is added.** `lookup_kernel` in
`lpma_lookup_bench.cu` is `locate_leaf_kernel_mixed`'s query branch unchanged,
including the binary search for the segment's last live slot, followed by a
scan of the segment it lands on for a key equal to the query. That is the same
shape used on GPMA, whose shipped code has no query at all: the baseline's own
descent, then an equality test. The descent is the part that is LPMA's design,
and the equality test is one comparison per slot of a segment the descent has
already brought into cache.

The levels run `0` to `tree_height` **inclusive**, which is how far the scan
has to be willing to look. `alloc_or_del_levels` fills
`levels_key_ptr_array[i]` for every `i` up to and including the new height
(`rpma.cuh:1637`), and the slot count LPMA itself uses is
`(seg_length << (tree_height + 1)) - seg_length` (`rpma.cuh:1542`), which is
the sum of `seg_length << i` over that same closed range. The descent loop
stops at `idx == tree_height` because it has arrived, not because it has run
out of levels.

**One optimisation was deliberately not copied.** `locate_leaf_kernel_mixed`
stages its top five levels into shared memory with a `memcpy` by thread 0 of
every block. That would help a lookup batch too, since every thread descends
the same top levels, but it is a tuning of LPMA's batch path rather than part
of the structure, and adding it would measure a tuned LPMA against untuned
baselines.

Insertions still go through `update_rpma` unchanged, so the pipeline the
queries are measured against is the one the insertion study measures. The
throwaway query buffers `update_rpma` requires are passed empty, exactly as
`lpma_scan_bench.cu` passes them.

### LPMA's key was widened, because as shipped it cannot hold these graphs

The key is one 64-bit word split into a source field, a destination field and
a timestamp (`rpma.cuh:47-54`). As shipped the two vertex fields are 22 bits
each, so the largest vertex id LPMA can represent is 4,194,303 and the largest
graph it can hold is scale 22. Above that the shifts run off the end of the
word, the destination field overlaps the source field, and two different edges
share a key. At scale 24, 965,266 of 1,048,576 queries had ids that did not
survive a round trip through the key.

`LPMA_WIDE_VERTEX_FIELDS`, on by default, derives the layout from two field
widths instead: 27 bits of source and 28 of destination, which carries scale
27. The destination field is a bit wider because its top two values are not
usable ids, `NBR_END` being the row wall `get_nbrlist_kernel` stops on and the
value above it making a key of all ones, which is `KEY_NONE`. The bits come
out of the timestamp, which goes from 20 to 9 and which nothing in these
studies reads: every bench packs time 0 and passes `thres` 0 to `update_rpma`,
so the `(key & TIME_MASK) < thres` filters never fire, and the scan's time
range arrives in a separate constraint word rather than in the key. Setting
the flag to 0 restores the shipped widths, and the shipped constants are kept
beside the new ones.

This is the only change to a baseline's data layout in the study, and it
applies to LPMA's insertion, scan and footprint rows as much as to its lookup
rows.

### GPMA's search is its own routine with the write removed

`locate_leaf_kernel` is how insertion finds where a key belongs, and it is a
lookup: a `tree_height` bit-descent, `keys[prefix | current_bit] <= key`,
landing on a segment, after which `handle_del_mod` scans `seg_length` slots
for the exact key.

**So a PMA lookup is not `O(log n)`, and the reason is the gaps.** A PMA holds
its keys in order but pads each segment to a density bound with `KEY_NONE`,
which in GPMA is `0xFFFF...F` and therefore the maximum, so a segment's tail
sorts above the next segment's head and the array is not globally ordered. A
plain binary search over the capacity is invalid. The cost is the descent plus
a segment scan.

### Hornet scans, and there is no sorted variant to run

Hornet has no point query. `HornetQuery.i.cuh` offers `max_degree`,
`max_degree_id`, `getCSR` and `getCOO`, and none of them answers whether an
edge is present, so the query is a linear scan of the vertex's block.

**What we implemented.** `lookup_scan_kernel`, one thread per query, walking
`vertex.neighbor_ptr()` from 0 to `vertex.degree()` and breaking on a match.
The accessors are Hornet's, from `Vertex.cuh:87` and `Vertex.cuh:116`; the
traversal is ours. cuSTINGER's `lookup_kernel` is the same shape over
`getAdj()[v]->dst` bounded by `getUsed()[v]`.

The early exit is why the `hits` and `misses` sets separate for these two: a
hit stops on average halfway through the list and a miss reads all of it, so
the miss column is the one that shows the full degree cost. Neither kernel is
tuned beyond that; there is no warp cooperation, no vectorised load and no
binning by degree, because the point is to measure what the layout costs to
search and not how well we can write a search.

A binary search looks available and is not. The base adjacency does arrive in
key order, because `graph_source` hands every baseline a canonically sorted
edge list, and Hornet's `insert` does sort: it calls `batch.preprocess`, whose
first act is `sort()` (`BatchUpdate.i.cuh:495`). But that sorts the **batch**,
and `appendBatchEdges` then appends it to each vertex's block rather than
merging it in order. After one window a block is a sorted prefix followed by a
sorted run, and a binary search over the whole block returns false negatives
on exactly the edges the pipeline just inserted.

**Hornet ships no method to sort a vertex's block.** The only two places it
sorts anything are `getCSR(bool sortAdjacencyList)` and
`getCOO(bool sortAdjacencyList)`, and neither touches the structure: `getCSR`
allocates a fresh `temp_src` of `nE()`, an `SoAData` index of `nE()` and an
offset array of `nV()+1`, flattens every block into that COO, and sorts the
**copy** (`HornetQuery.i.cuh:70-91`). The vertex blocks are left exactly as
they were.

So the only way to obtain a searchable Hornet is to rebuild the whole graph
into a new sorted CSR after every window, which defeats the purpose of a
dynamic data structure: the reason to hold a graph in a mutable structure is
that an update does not cost a rebuild. A study that granted Hornet a
per-window rebuild would no longer be measuring Hornet. It would be measuring
a static CSR that happens to be reconstructed from Hornet, and its lookup
number would belong to the CSR.

There is therefore **one** Hornet row, scanning, with `index_ms` 0.

### cuSTINGER could be searched, and is not, on purpose

cuSTINGER is the opposite case and the distinction is worth keeping straight.
It ships `edgeInsertionsSorted` beside `edgeInsertions`
(`cuStinger.hpp:157-158`), and that path is a genuine order-preserving merge:
`deviceUpdatesMerge` marks duplicates with `intersectCount` and then calls
`mergeYintoX(d_adj[tid]->dst, ...)`, a backward merge that walks both runs
from the end, compares `X[xcur] - Y[ycur]` and writes the larger to
`X[xcur + ycur + 1 - numDups]` (`cuStingerInsertions.cu:414-432`). Both inputs
must be sorted and the output is sorted, so cuSTINGER can hold a sorted
adjacency through insertion in its own shipped code, with no rebuild. The base
adjacency it needs is already sorted, because `graph_source` hands every
baseline a canonical edge list.

So a binary search is genuinely available to cuSTINGER, unlike Hornet. We run
the **unsorted** path anyway, and the reason is comparability rather than
principle: `edgeInsertionsSorted` is a different insertion operation from the
`edgeInsertions` the insertion study measured, so a lookup study built on it
would report insert times that do not match that table, and the merge is
strictly more work per window than the append it replaces. Its lookup would be
faster and its insertion slower, and mixing the two would leave neither
comparable.

`cuStinger` therefore reports `scan` with `index_ms` 0. The sorted variant is
a real ablation rather than an impossibility, and it is the one place in this
study where a scanning baseline could be moved to `search` without rebuilding
the graph.

---

## The query set is the experiment

Three mixes and two draws, so six cells per baseline per scale per
percentage.

| mix | what it asks |
|---|---|
| `hits` | every query is an edge the base graph holds |
| `misses` | every query is a pair absent from the base **and** from the whole batch |
| `mixed` | 50/50, interleaved |

Misses matter because they force every structure to its worst path: a scanning
baseline reads the whole neighbour list rather than stopping early, and a
probe has to exhaust its bucket. Reporting only hits would flatter the
scanning systems.

| draw | what it concentrates on |
|---|---|
| `edge` | a query's major comes from the edge list, so it is degree-weighted and hubs dominate |
| `vertex` | it comes from the vertex set, so the long tail dominates, which at edge factor 16 is mostly low degree |

These two reverse the ordering of the three scanning baselines, which is why
neither is chosen on the reader's behalf.

**Mixed is interleaved, not concatenated.** All hits followed by all misses
would give every warp a uniform answer and hide the divergence a real mixed
workload causes, so the halves are shuffled together.

**Hits come from the base graph and misses are screened against the base and
the whole batch.** That is what makes a query's answer constant: nothing is
ever deleted and the batch is the only thing inserted, so no query can change
its answer as windows land. One query set therefore has one expected answer at
every window and for every baseline.

---

## Correctness is checked, and it is outside the timer

Because the answer is known before the query runs, the check is exact and
needs no second structure to compare against. `wrong` counts the results that
disagree with it. A row with `wrong > 0` is not a slow lookup, it is an
incorrect one, and `collect.py` lists it separately rather than averaging it
into a table.

The comparison is a reduction over the result buffer taken after `lookup_ms`
has been recorded, so it cannot be mistaken for part of the query cost. What
is inside the timer is the query kernel and nothing else: the query set is
generated once per process and the result buffer is allocated once, both
before the pipeline starts.

---

## Warm-up

Two levels, because there are two cold effects.

**Per window, inside each bench.** One untimed pass runs before the timed one,
so the timed pass does not pay for pulling the structure into L2 or for
growing the RMM pool. The scan study measured that as enough to invert the
ordering of two passes over the same data.

**Per baseline, in the runner.** A cold GPU is a slow GPU: the first kernel of
a process pays for the clocks ramping from idle, and that is per device rather
than per structure, so a bench's own warm-up cannot remove it. `run_lookup.sh`
therefore runs one short real workload on the device before each baseline, at
scale 20 so it costs seconds, and discards its output. It is per baseline and
not per group because a baseline that follows a long-running one starts on a
device whose clocks have dropped back.

---

## LANCE runs all three modes

`molt_lookup_mode_t` is three decompositions rather than a tuning ladder, and
the header on it says so outright, so each is run and each gets its own row.

| mode | row | what it does |
|---|---|---|
| `thread_per_query` | `LANCE thread` | one thread per query, serial compares in registers, 32x the queries in flight |
| `warp_per_query` | `LANCE warp` | one warp per query, the block compare is a single instruction, 31 lanes idle |
| `level_per_thread` | `LANCE level` | four lanes per query, so a warp holds eight and still issues 32 independent requests |

`level_per_thread` is the mode built for depth, and depth is what accumulates
through this pipeline, which is the reason the ablation belongs in this study
rather than in a footnote. Its work id is computed rather than looked up,
`q = t / tile` and `l = t % tile`, with no prefix sum and no work list,
deliberately: a lookup batch is consumed once, so building a list of
(query, level) pairs would have to read every descriptor first, the same
random 16-byte read the lookup itself makes, and could never amortise it.

---

## Files here

| | |
|---|---|
| `run_lookup.sh` | the sweep that produced everything in `results/` |
| `collect.py` | parses the `LOOKUP` lines out of `logs/` into `results/`, keyed on (baseline, scale, pct, mix, draw, window), ordered by mtime so a later log wins |
| `results/results.tsv` | every measurement, one row per window |
| `results/table.md` | ns per query at the last window of each percentage, one table per scale, mix and draw, plus the mechanism each row used and the rows excluded for answering wrongly |
| `logs/*.log` | the raw runs |

## Harness source

| | |
|---|---|
| `LANCE/cpp/tests/benchmarks/lookup_report.h` | the one `LOOKUP` line every binary prints |
| `LANCE/cpp/tests/benchmarks/scan_stages.h` | the window plan, shared with the scan study so both see identical edges in identical order |
| `LANCE/cpp/tests/benchmarks/<name>_lookup_bench.cu` | one binary per baseline |
| `LANCE/cpp/tests/utilities/graph_source.{h,cu}` | the base graph, the batch, and `query_init`, which draws the query set and its known answer |
