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

## Paper figures produced here

One subsection per figure, named by the `--figure` argument that produces it.
Only Figure 3 is implemented so far; everything else in this directory is the
whole-graph scan that figure is built on top of.

### Figure 3. Mixed update and scan under I1 and I2

**Measures** the time to walk the neighbourhoods a batch asked for, on a
structure that is absorbing insertions from the same batch, with the split
between the two set by a ratio.

**What the ratio is.** A batch holds insertions and scans together, and the
percentage names the **update** share of the operations in it. It never cuts
into a neighbour list: a scan operation is one source vertex with its whole
1-hop neighbourhood read. So a window of 100 insertions at the 25% setting is
a 400-operation batch, 100 insertions and 300 vertices scanned in full, and at
the 75% setting it is 100 insertions and 33 scans. The vertices are drawn
uniformly from the whole vertex set and not from the window's endpoints, so a
vertex the window never touched is as likely to be asked for as a hub it just
grew.

**Only the walk is timed.** `walk_ms` is the traversal with the neighbours
counted and not stored, and it is the column this figure plots. There is no
materialising pass: three of the seven materialise through a whole-graph call
that takes no vertex list, so a `scan_ms` beside a sampled walk would be the
one column that is not comparable. The insertion half of the batch is timed
separately as `insert_ms` and is never folded into the scan number.

**Flags**

```bash
./run_scan.sh --figure 3
```

which expands to scales 22 to 27, batches of 0.1, 1 and 10 percent of the
base cut into ten windows, update shares of 25, 50 and 75 percent, and one
sweep per arrival model:

```
I1   --stream_order uniform --stream_shape monotone    --stream_hot 0 --batch_gamma 1
I2   --stream_order bursty  --stream_shape alternating --stream_hot 3 --batch_gamma 1.5
```

LANCE additionally runs behind `--inline_low_degree 1 --partition 1
--iceberg 1 --sector 1 --deep_levels 1 --rmm_pool --scan_work 0`, which the script holds and
which is not optional. The four raw stream flags are refused alongside
`--figure`, because overriding one of them gives a stream that is neither I1
nor I2.

**Why the ladder stops at 10, and the bound is I2's rather than I1's.** At
the 25% setting a window of W insertions carries 3W scans, and the draw is
without replacement, so 3W cannot exceed the vertex count: past that the draw
is cut to |V| and the row goes on reporting a ratio it is no longer running
at.

Under I1 the windows are even, so with edge factor 16 and ten windows a
window holds `0.016p·|V|` edges at `--pcts p` and 3W reaches |V| at p = 20.8.
Twenty would fit.

Under I2 they are not, and this is what sets the limit. `--stream_shape
alternating` with `--stream_hot 3` makes a hot window four times a quiet one,
so five hot and five quiet weight to 25 and a hot window takes 16 percent of
the batch against a 10 percent mean. At `--pcts 20` a hot window is `0.51·|V|`
edges and asks for `1.54·|V|` scans, which is cut to |V| — 1.95W rather than
3W, so those five windows run at about 34 percent updates while the row still
says 25. At `--pcts 10` a hot window asks for `0.77·|V|` and fits, which is
where the ladder stops. 40 and 80 are left to Figure 1, where there are no
queries to size.

A clamped row is still visible rather than silent: `scan_V` reports how many
vertices were actually asked for, so a cell that hit the bound can be caught
by comparing it against `window_E`.

**Plotted from** `walk_ms` against the ratio, off the `SCAN` rows, ten per
cell, with `scan_V` as the operation count and `scanned_E` as the neighbours
returned.

**Relates to** *Towards Sufficient GPU-accelerated Dynamic Graph Management:
Survey and Experiment* (Lin, Zou, Su, PVLDB 18(3):599-612) in two places. The
workload is its **Figure 7**: "we first choose three update-query ratios: 25%,
50%, and 75% updates... We use edge existence check and neighborhood scan as
possible queries here." The draw is its **section 5.3**: "We uniformly sample
vertices for 1-hop neighborhood scans."

**One thing their Figure 7 is not.** It is pipelined, not concurrent. LPMA
wins it by reordering the batch and running every update before every query,
and the survey says the other six "do not provide native support for mixed
workloads, suffering from the overhead of switching between update and query
logic." Their concurrent experiment is Figure 13, where they added a
coarse-grained lock to LPMA's tree and fine-grained locks to faimGraph's pages
themselves. This figure is the pipelined one.

**Ours** is the arrival model. Their mixed batch has one stream; this one runs
both, so the query load oscillates with the update load rather than arriving
at a constant rate: under I2 a hot window takes four times the insertions and,
because the query count is tied to the insertion count, four times the scans.

---

## Reproducing it

Nothing is built or run on the host. `run_scan.sh` drives everything through
`docker exec`, and the two names it needs come from the environment:

| | |
|---|---|
| container | `$LANCE_CONTAINER` |
| conda env | `$LANCE_CONDA_ENV` |

To compile or run anything here by hand, use the same pair:

```bash
docker exec "$LANCE_CONTAINER" bash -lc \
  "source /opt/conda/etc/profile.d/conda.sh && conda activate $LANCE_CONDA_ENV && ..."
```

Build the tree first. NOTE 2026-10-02: the runner used to compile its seven
targets and no longer does. It measures what is on disk, so that a sweep
cannot quietly become a build:

```bash
cd dynamic_datastructure_baselines/LANCE
./build.sh libcugraph
```

Then:

```bash
cd figure_script/scan/scan_after_insertion
export LANCE_CONTAINER=<your container>   # optional; overrides the default
./run_scan.sh --figure 3               # exactly Figure 3, both arrivals
./run_scan.sh --figure 3 --arrivals I2 # one arrival model
./run_scan.sh --figure 3 --ratios 50   # one update share
./run_scan.sh --figure 3 --scales 24   # the preset, narrowed
./run_scan.sh --figure 3 --only "MOLT HORNET" --scales 24

./run_scan.sh                          # scales 24 and 25, the full ladder
./run_scan.sh --scales 24
./run_scan.sh --pcts "0.1 1 10"
./run_scan.sh --windows 5
./run_scan.sh --only MOLT
./run_scan.sh --verify                 # add the untimed edge-list check
./run_scan.sh --graphs ../../../../real-world-datasets   # R-MAT, then datasets
./run_scan.sh --graphs ../../../../real-world-datasets --scales ""   # datasets only
```

### Which GPU runs what

With no `--only` the sweep runs six groups at once, one group per device, and
the baselines inside a group run one after another so that no two of them ever
share a device:

| device | baselines |
|---|---|
| 0 | `GPMA` `LPMA` |
| 1 | `CUSTINGER` |
| 2 | `GUNROCK` |
| 3 | `FAIMGRAPH` |
| 4 | `MOLT` |
| 5 | `HORNET` |

`--only` overrides the grouping and spreads instead: the first named baseline
gets device 0, the second device 1, and so on, so `--only "GPMA LPMA"` runs
both at the same time rather than serialising them on device 0. A name that is
not in the table above is refused rather than silently skipped.

R-MAT runs before any dataset, so an early abort still leaves the comparable
rows on disk. A real-world sweep needs no extra flag: the base is the whole
file and the batch is generated from its degree distribution, as the
graph-sources section below explains.

The script runs the six GPU groups side by side,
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

### Two graph sources, and where each one's batch comes from

`--rmat_scale N --rmat_edge_factor N` generates the synthetic graph;
`--file PATH` reads one of `../../../../real-world-datasets`. The two are
mutually exclusive and `--file` wins if both are given. **In both cases the
base is the whole graph**, so a row labelled with a dataset is measured on that
dataset and the base edge count is the file's.

The batch is what differs. R-MAT draws it from a **second generator stream**,
seed 1 against the base's seed 0, then differences it against the base. Because
it is the same generator, the batch carries the base's degree skew: a vertex
receives new edges in proportion to the edges it already holds, so hubs are hit
and spill, level escalation and block reallocation actually fire. That one
property is what makes the insertion cost representative.

A real-world file has no generator behind it, so the batch is drawn from the
**base graph's own degree distribution** instead: both endpoints sampled in
proportion to degree, then canonicalized and differenced against the base
exactly as the R-MAT batch is. This reproduces the property above rather than
approximating the dataset's evolution. The draw needs no prefix sum and no
alias table, since a uniform index into the two endpoint arrays laid end to end
already yields a vertex with probability proportional to its degree — a vertex
appears there once per incident edge.

Generation is deliberately symmetric with R-MAT rather than held to a stricter
standard. The R-MAT batch is itself a model draw, not real edges, so requiring
real edges on the real-world side would have meant withholding part of each
file and measuring a subsample: at the 80% top of the ladder the base would be
`1/1.8` of the file, which turns roadNet-TX into a 1.07 M-edge graph against
R-MAT s24's 268 M. The full graph is worth more than the batch's provenance.

Two things this is **not**, both worth knowing before reading a real-world row:

- It is not the dataset's real evolution. A degree-weighted pair joins two
  vertices with no regard for locality, so the batch has the base's degree
  distribution but not its clustering or its assortativity, and new edges in a
  road network are not geographically plausible. That does not affect what this
  study measures, because insertion and scan cost depend on *which* vertices
  receive edges rather than on whether the edge is topologically sensible. It
  does affect a study whose **output** depends on topology, so a PageRank or a
  triangle count over the grown graph has to be read with this in mind.
- It is not the uniform draw this replaced. Sampling the vertex set uniformly
  gives every vertex the same expected number of new edges, so on
  `soc-twitter-2010` almost every new edge lands on a degree-1 vertex and
  almost none on a hub, and the growth paths never fire.

The generator works in rounds, because a degree-weighted draw collides with the
base far more often than a uniform one: hub-hub pairs are both drawn frequently
and likely to already be edges, which is the same skew that makes the draw
worth doing. Each round oversamples, drops self loops and duplicates, removes
what the base already holds and what an earlier round already took, and appends
the rest. If twelve rounds cannot fill the batch it aborts rather than
returning a short one, since a batch that under-delivers would be reported
under the percentage it failed to reach.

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

A mixed batch has no materializing sink at all, so its rows carry `scan_ms` at
-1 and `total_ms` falls back to `index_ms + walk_ms`. That is the only case in
which the two definitions differ.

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

**Every baseline now has a walk sink, but Hornet reports it in the wrong
field.** LANCE, cuSTINGER, faimGraph, GPMA, LPMA and Gunrock each run two
passes over the same traversal and fill `walk_ms` and `scan_ms` separately.
Hornet runs only the walk, with a per-thread accumulator and no stores, and
emits it positionally as `scan_ms` with `walk_ms` at -1, because its
materializing variant was removed when the atomic turned out to dominate it.

Until that field is moved, two things follow and both are traps. `collect.py`'s
per-percentage table is keyed on `scan_ms`, so it compares Hornet's walk
against the other six's materialization, and its walk-against-materialize
table filters on `walk_ms >= 0` and therefore drops Hornet entirely. Read the
walk comparison off `walk_ms` for the six and off `scan_ms` for Hornet until
Hornet sets `walk_ms` and leaves `scan_ms` at -1.

Figure 3 is not affected by this. In a mixed batch every baseline including
Hornet reports its walk in `walk_ms` and leaves `scan_ms` at -1, so the column
to read is the same for all seven.

**The logs in `logs/` predate the walk sinks.** They were produced on
2026-09-29 against binaries that materialized in every baseline; the five walk
sinks and Hornet's rewrite landed on 2026-09-30. So `results/` carries
`walk_ms` for LANCE alone and its `scan_ms` column is a materialize timing for
everything. Nothing in `results/` should be quoted until the sweep is re-run.

**Real-world datasets are parsed on the host.** `graph_file_reader` slurps the
whole file and builds host vectors before anything reaches the device, so
`it-2004_edges_symmetric.csv` at 36 GB and `soc-twitter-2010.csv` at 9.4 GB
need that much host memory plus the device copy. Sweep the small ones first.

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
