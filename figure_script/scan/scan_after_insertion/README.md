# Neighborhood scan after insertion

LANCE against six GPU dynamic graph systems, measured as the time to retrieve
the neighbors of every vertex from a structure that has just absorbed a batch.

Companion to `../../memory_footprint/memory_foot_print_graph_creation`, which
measures the structures after construction, and to
`../../Insertion/insertion_memory_and_runtime`, which measures the insertion
itself. The environment, the container, the edge list and the baselines are
those two READMEs'; read the insertion one first for anything this one does not
repeat. Only what is specific to scanning is documented here.

---

## Reproducing it

Nothing is built or run on the host. `run_scan.sh` drives everything through
`docker exec`, and the two names it needs are at the top of the script:

| | |
|---|---|
| container | `lucid_burnell` |
| conda env | `ppopp-dynamic-graph` |

To compile or run anything here by hand, use the same pair:

```bash
docker exec lucid_burnell bash -lc \
  'source /opt/conda/etc/profile.d/conda.sh && conda activate ppopp-dynamic-graph && ...'
```

```bash
cd figure_script/scan/scan_after_insertion
./run_scan.sh                          # scales 24 and 25, the full ladder
./run_scan.sh --scales 24
./run_scan.sh --pcts "0.1 1 10"
./run_scan.sh --windows 5
./run_scan.sh --only MOLT
./run_scan.sh --verify                 # add the untimed edge-list check
```

The script builds the seven binaries, runs the six GPU groups side by side,
writes one log per baseline, scale and percentage into `logs/`, then calls
`collect.py` to regenerate `results/`. Nothing in `results/` is written by
hand, and `collect.py` can be re-run on its own since it only parses `logs/`.

The groups are pinned so they run concurrently without sharing a device: GPMA
and LPMA together on GPU 0, then cuSTINGER on 1, Gunrock on 2, faimGraph on 3,
LANCE on 4 and Hornet on 5. Each group warms its device with a throwaway run
before the first timed cell.

---

## What is being measured

### The protocol

Build the base graph, insert one percentage of it as a batch cut into ten
windows, and after **every window** scan the whole graph and time it. The
ladder is 0.1, 1, 10, 40 and 80 percent, and each percentage is its own
process that builds the base fresh, exactly as the insertion study does.

**Percentages are not cumulative, and that is deliberate.** An earlier version
ran the whole ladder on one structure, which put a hub through fifty
consecutive spills; LANCE reached `molt_max_levels = 11` and aborted during the
40 percent stage. That measures the ladder rather than the scan. Within a
percentage the windows *are* cumulative, so window 9 always scans a structure
that already absorbed windows 0 through 8.

### Two sinks, because walking and materializing are different costs

A scan is a traversal, read the neighbors of every vertex, but a caller
normally wants those neighbors somewhere. Those are separate costs and the
study reports them separately rather than picking one.

`walk_ms` is the traversal with the neighbors counted and not stored, which is
what the layout costs to read. `scan_ms` is the same traversal writing every
key into a buffer, which is what a caller pays to get the neighbors out. The
difference between them is the materialization, and `collect.py` prints it as
`store_ms`.

Reporting only the walk would hide something real. Hornet measured 14.0 ms per
scan at scale 24 materializing into
`keys[off[src] + atomicAdd(cursor + src, 1)]`, against 2.5 ms for the
identical traversal with a per-thread accumulator. That gap is not an artifact
of this harness: `binarySearchKernel` computes the intra-vertex offset inside
its own lambda and then calls `op(vertex, edge)`, and the documented operator
forms are `void operator()(Vertex)` and `void operator()(Vertex, Edge)`,
neither of which carries a position. A Hornet caller that wants the neighbors
in a buffer therefore has no way to avoid an atomic per edge. That is a cost of
its enumeration API, and it is charged to `scan_ms` and not to `walk_ms`.

One thing that gap does **not** establish: the 14.0 against 2.5 was never
separated into the atomic and the 260 MB of scattered stores, because the two
versions differ in both at once. Attribute it to materializing, not to the
atomic specifically.

**Both passes run inside the same window, and one untimed pass runs first.**
Two separate sweeps would have to replay insertion exactly for the two numbers
to describe the same structure. And whichever timed pass goes first pays for
pulling the structure into L2 and for growing the RMM pool, which at scale 20
was enough to put LANCE's walk *above* its materializing pass, 0.53 ms against
0.37. With a warm-up pass ahead of both, the same measurement reads 0.31
against 0.38.

### Correctness is checked outside the timer

The walk carries its own per-vertex counter, so `scanned_E` must equal the
edges the structure holds on every window; a row whose `ok` is 0 is a wrong
scan rather than a slow one and `collect.py` keeps it out of the tables. Note
that the count comes from the **walk**, not from the size of the key buffer:
the buffer is sized by a prefix scan over the degrees, so comparing its length
against `expect_E` would pass whether or not the traversal wrote anything into
it.

With `--verify`, the materializing pass's keys are compared as a multiset of
`(src, dst)` pairs against every edge handed to the structure. The count check
alone cannot catch an insertion that both under-reports and under-stores by
the same amount; this one can. It is off by default because it sorts both
sides and roughly doubles the resident memory. Each check is therefore fed by
the pass it is not checking.

### The phases

`index_ms` is whatever a structure must rebuild before it can traverse,
`walk_ms` and `scan_ms` are the two sinks above, and `total_ms` is
`index_ms + scan_ms`, the only column every baseline fills.

For LANCE this split is why `molt_extract_adjacency` is built from two pieces.
`molt_extract_prepare` does the per-vertex work and is charged to `index_ms`;
`molt_extract_launch` is the two bin kernels and nothing else. **Both sinks
launch from the same plan**, so `walk_ms` and `scan_ms` differ by the store and
by nothing else, and neither carries the prepass. Measured at scale 25 that
prepass is 1.39 ms against a 4.64 ms walk, so leaving it inside the scan had
been comparing a traversal against a traversal plus a prepass — Hornet reports
the same class of work separately.

The two indexes also behave differently as the graph mutates, which is worth
reading off the tables rather than only the totals. LANCE's is flat, 1.39 ms at
scale 25 and 2.68 at scale 26 from 0.1% through 80%, because it is per vertex.
Hornet's grows with the batch, 0.33 to 1.85 and 1.30 to 4.45 over the same
ladder.

| baseline | index |
|---|---|
| LANCE | `molt_extract_prepare`: the offsets prefix scan over every vertex, the host read that sizes the key buffer, its allocation, and the partition into the thread and warp bins. `--scan_work 1` rebuilds the bucket work list instead |
| Hornet | `load_balancing::BinarySearch`, rebuilt after every window |
| GPMA, LPMA, Gunrock | none separable: they balance inside the scan kernel, so the cost is in `scan_ms` |
| cuSTINGER, faimGraph | none at all: a thread or a warp per vertex, so a hub straggles |

**LANCE does not build a work list by default.** The flat one-thread-per-bucket
list exists so a hub cannot straggle a warp, and rebuilding it after a window
measured 46 ms against a 4 ms scan at scale 24, flat across every percentage,
while changing neither the output nor the scan time. On this R-MAT it is pure
overhead. `--scan_work 1` keeps the ablation available.

---

## Baseline changes

Every edit is annotated in place with a `NOTE: MODIFIED FROM THE ORIGINAL`
header giving the reason, with the original code preserved in a comment.

| baseline | file | change |
|---|---|---|
| Hornet | `primitives/LoadBalancing/BinarySearch.i.cuh`, `BinarySearchKernel.cuh` | `apply` sized its grid from a runtime shared-memory query, `xlib::DeviceProperty::smem_per_block<vid_t>(BLOCK_SIZE)`, while `binarySearchKernel` consumes items by a compile-time one, `xlib::smem_per_block<vid_t, BLOCK_SIZE>()`, which reads an architecture table indexed by `__CUDA_ARCH__`. On sm_120 the table does not know the architecture, the two disagree, and the tail of the work list is never visited: every scan returned exactly 96% of the edges, identically at scales 16, 18, 20 and 22, 61,648,896 of 64,216,041 at s22. The kernel's own constant is now read back once from the device and used to size the grid. Found by the count check, which is the reason it exists. |

---

## Known limitations

**Gunrock uses a larger slab pool from scale 25 up, and it is the insertion
that forces it, not the scan.** `SlabHashGraphBase` allocates one eager pool
for every overflow slab in the graph, sized by
`slab_alloc_par::log_num_mem_blocks = 8` and `num_super_blocks = 32`, which is
1.00 GiB. Once cumulative insertions need more than it holds, the device-side
allocator spins in `warp_allocate` with no exhaustion exit: the cell makes no
progress and burns the cap. Measured at scale 25, 10%, windows 0 through 2
complete in about 120 ms each and then window 3 enters a single
`cudaDeviceSynchronize` and does not return; fourteen consecutive gdb samples
showed the host asleep in that sync with the GPU pinned at 100%, and the
phase markers put it inside `InsertEdgesBatch`. The insertion benchmark stalls
in the identical place at the identical cell, so this is Gunrock's limit
rather than either harness's.

The pool is a compile-time template argument, so it cannot be a runtime flag
the way `GUNROCK_LOAD_FACTOR` is, and `num_super_blocks` cannot be raised
because the slab address gives the super block index only five bits. So
Gunrock runs on `GUNROCK_BIGPOOL_SCAN_BENCH`, the same source built with
`SLABHASH_LOG_NUM_MEM_BLOCKS=11` for an 8 GiB pool, at **every** scale rather
than only the large ones, so all of its rows come from one build.
`run_scan.sh` records the binary in each log's header.

The size was measured rather than assumed. A pool that is too small does not
slow the cell down, it stops it: the window never completes and no further
line appears. At scale 25:

| pool | 10% | 20% | 40% | 80% |
|---|---|---|---|---|
| 1.00 GiB, shipped | stalls at window 3 | stalls | stalls | stalls |
| 2 GiB | 10/10 | 10/10 | stalls at window 3 | stalls at window 3 |
| 4 GiB | 10/10 | 10/10 | 10/10 | reached window 9 |

At 8 GiB the worst cell, scale 26 at 80%, completes windows steadily at about
23 s each, which fits the 3600 s cap.

The pool is allocated eagerly, so all 8 GiB appears in Gunrock's `total_MiB`
on every cell, including the small ones that do not need it. That is accepted
because this study measures scan time; `../../memory_footprint` is where
Gunrock's memory is measured.

**Gunrock's own traversal is far slower than its bulk conversion.** Its walk
goes through `graph::ParallelIterator`, which is what
`oprtr/simple_advance/kernel.cuh` uses and therefore what every Gunrock
algorithm walks with, and it measures 2.4 s per scan at scale 25 against 20 to
38 ms for `ToCsr` on the same structure. The cause is in the iterator: for any
slab past the first, `neighbor(idx)` searches the buckets linearly to find the
base slab and then follows the slab chain, on every neighbour access.

**Only LANCE reports both sinks.** Hornet walks but does not materialize, so
its `scan_ms` is a walk and its `walk_ms` is -1; cuSTINGER, faimGraph,
Gunrock, GPMA and LPMA materialize but do not walk. So the walk column is
comparable across LANCE and Hornet, and the materialize column currently has
only LANCE in it. Giving Hornet the same two-pass treatment LANCE has is what
restores the write-against-write comparison.

**GPMA and LPMA cannot run scale 26, for different reasons.** LPMA's
`SIZE_TYPE` is `unsigned int`, and at scale 25 it already holds 1,073,741,792
slots across 25 levels; scale 26 doubles that and the slot arithmetic
overflows, which surfaces as a repeated illegal memory access at
`rpma.cuh:1415-1416`. GPMA runs out of memory: `update_gpma` allocates
`tmp_update_keys` and `tmp_update_values`, each the full array size, while the
live arrays are still allocated, so rebalancing needs roughly three copies.
Its resident footprint at scale 25 is only 29 GB of the device's 97.9 GB, so
the structure fits and the transient triple does not. GPMA therefore also
loses scale 25 at 80%, where it died during insertion after 8 of 10 windows.
Both failures are at graph creation for scale 26: each cell lasted 2 to 4
seconds and emitted no windows at all.

**faimGraph is timed through `verifyGraphStructure`.** That is its only path
which walks every vertex's page list and materializes the adjacency, so it is
both its enumeration and, for now, a materializing one.

**Gunrock is timed through `ToCsr`.** Likewise its own path, which drains the
per-vertex hash tables and their overflow slabs into a CSR.

---

## Files here

| | |
|---|---|
| `run_scan.sh` | the sweep that produced everything in `results/` |
| `collect.py` | parses the `SCAN` lines out of `logs/` into `results/`, keyed on (baseline, scale, pct, window), a later log winning |
| `results/results.tsv` | every measurement, one row per window |
| `results/table.md` | the generated tables: per window, per percentage, and the rows excluded for failing the count check |
| `logs/*.log` | the raw runs, one per baseline, scale and percentage |
| `figures/` | the plotting script and its output |

## Harness source

| | |
|---|---|
| `LANCE/cpp/tests/benchmarks/scan_report.h` | the one `SCAN` line every binary prints |
| `LANCE/cpp/tests/benchmarks/scan_stages.h` | the window plan, so every baseline receives identical edges in identical order |
| `LANCE/cpp/tests/benchmarks/<name>_scan_bench.cu` | one binary per baseline |
| `LANCE/cpp/tests/utilities/graph_source.{h,cu}` | one base graph and one batch for every baseline |
