# Sliding-window update

LANCE against six GPU dynamic graph systems, measured the way PVLDB
11(1):107-120 measures an "update": every window deletes expired edges and
inserts arrived edges, so the live edge count never changes.

Companion to `../../Insertion/insertion_memory_and_runtime`, which measures a
growing insertion, and to `../../deletion`, which measures a deletion on its
own clock. The environment, the container, the edge list and the baselines are
those READMEs'; read the insertion one first for the batch model, which this
study reuses unchanged. Only what is specific to the sliding window is
documented here.

There is no `collect.py` in this directory by design.

| file | what it is |
|---|---|
| `run_update.sh` | the sweep: scales, percentages, arrival models, fusion, real-world files |
| `logs/` | one log per baseline, graph, percentage, arrival model and fusion setting |
| `results/`, `figures/` | empty until a run has produced something |

The benchmarks themselves are `<baseline>_update_bench.cu` under
`dynamic_datastructure_baselines/LANCE/cpp/tests/benchmarks`, one per system,
and `update_report.h` beside them is the output contract.

---

## Paper figures produced here

One subsection per figure, named by the `--figure` argument that produces it.
Only Figure 2 is implemented so far.

### Figure 2. Sliding-window update under I1 and I2

**Measures** the time one slide of the window costs, where a slide expires a
window's worth of the oldest live edges and admits a window's worth of
arrivals, so the live edge count never moves.

**Flags**

```bash
./run_update.sh --figure 2
```

which expands to scales 22 to 27, `--pcts 100`, `--windows "5000 500 50"`,
`--fuses 1`, and one sweep per arrival model:

```
I1   --stream_order uniform --stream_hot 0 --batch_gamma 1
I2   --stream_order bursty --stream_shape alternating --stream_hot 3 --batch_gamma 1.5
```

LANCE additionally runs behind `--inline_low_degree 1 --partition 1
--iceberg 1 --sector 1 --deep_levels 1 --rmm_pool`, which the script holds and
which is not optional. `--deep_levels 1` is what lets a hub carry more than
eleven levels at this scale; without it the sliding window aborts once a hub
grows past what the descriptor's height field encodes inline.

**Plotted from** `update_ms` off the `UPDATE` rows, with `fused` and
`mechanism` saying which case a baseline is in so the two are never averaged
together. `live_E` with `drift`, and `removed` with `expect_removed` and
`wrong`, are correctness gates rather than figure material.

#### How this is comparable to the GPMA paper

Three numbers have to agree for a slide here and a slide there to be the same
measurement, and all three do.

| | GPMA paper | Figure 2 |
|---|---|---|
| stream drains completely | yes, "until there are no new edges left in the stream" | yes, which is what `--pcts 100` means |
| slide, as a fraction of the resident graph | 0.02%, 0.2%, 2% | 0.02%, 0.2%, 2% |
| number of slides | 5000, 500, 50 | 5000, 500, 50 |

The first row is why `--pcts` is fixed at 100 and is not a ladder: anything
less leaves most of the base in place at the end, which is not their protocol.

The second row needs the arithmetic spelled out, because their percentages
look like different numbers. They start "with the initial subgraph consisting
of each dataset's first half of total edges" and their slide is 0.01%, 0.1% or
1% **of the whole dataset**, so measured against the half that is actually
resident the slide is twice that, 0.02%, 0.2% or 2%. Our base is the whole
graph and our arrival stream is a second one the same size, so at `--pcts 100`
the slide is `100% / windows` of the base, and `--windows 5000 500 50` gives
exactly 0.02%, 0.2% and 2%.

The third row then follows: their stream is half the dataset and ours is one
base, so dividing each by its own slide gives 5000, 500 and 50 slides either
way.

**Relates to** *Accelerating Dynamic Graph Analytics on GPUs* (Sha, Li, He,
Tan, PVLDB 11(1):107-120) in three places: the protocol is its Stream Setup,
the quantity is its **Figure 7**, the average time to process one shift of the
window, and the three slide sizes are its **Figures 8 to 10**.

It also relates to *Towards Sufficient GPU-accelerated Dynamic Graph
Management: Survey and Experiment* (Lin, Zou, Su, PVLDB 18(3):599-612) in one
place: the timestamp generator that produces the windows is its **Figure
3(b)**, which divides the time range into `g` equal intervals and controls
both `g` and the distribution to give hot and quiet periods.

**Ours** is I2's arrival order, the base being the whole graph with the
arrivals a separate second-seed draw rather than a withheld half of the same
list, the scale ladder, and the two halves timed separately on the five
systems whose API has two entry points.

---

## What an "update" means, and why we had to go and check

Every published throughput for these seven systems is an "update" rate, and
the word hides a decision. We read the GPMA paper and its shipped artifact
rather than assuming, because the whole protocol below follows from the
answer.

**It is insertion and deletion together, in one call.** The paper's Stream
Setup says so directly:

> To demonstrate the update performance of both insertions and deletions, we
> adopt a sliding window setup where the window contains a fixed number of
> edges. Whenever the window slides, we need to update the graph by deleting
> expired edges and inserting arrived edges until there are no new edges left
> in the stream.

The artifact agrees. `gpma_demo/gpma_demo.cu` builds one array of `step * 2`
keys per slide, the first `step` being new edges with value `1` and the second
`step` being already-inserted edges with `VALUE_NONE`, and hands the whole
thing to a single `update_gpma` call:

```c
for (int j = 0; j < step; j++) {
    int idx = half + i * step + j;          // arrivals
    hk[j] = ((KEY_TYPE) host_x[idx] << 32) + host_y[idx];
}
for (int j = 0; j < step; j++) {
    int idx = i * step + j;                 // expirations
    hk[j + step] = ((KEY_TYPE) host_x[idx] << 32) + host_y[idx];
}
thrust::fill(update_values.begin(), update_values.begin() + step, 1);
thrust::fill(update_values.begin() + step, update_values.end(), VALUE_NONE);
update_gpma(gpma, update_keys, update_values);
```

So a reported update time is the sum of an insertion and an equal-sized
deletion, and nothing in their numbers says what either costs alone. Four
further facts come out of the same reading and are each load-bearing below:

| fact | evidence |
|---|---|
| the base graph is exactly half the edge list | Table 2: Reddit 34.4M/17.2M, Pokec 30.6M/15.3M, Graph500 and Random 200M/100M |
| arrival order is random, with no distribution named | "we randomly set the timestamps of all edges in the Pokec, Graph500 and Random datasets. Then the graph stream of each dataset receives the edges with increasing timestamps" |
| expiry is oldest-first | "a sliding window which keeps track of the most recent edges" |
| insert and delete counts are equal in this model | "in the sliding window models where the numbers of insertions and deletions are often equal" |

---

## The protocol, step by step

1. **Generate the edge list.** R-MAT at the requested scale and edge factor,
   then `canonicalize`, which drops self-loops, sorts by (src, dst) and
   uniques. This is the base graph, and it is the same base the insertion
   study builds.

2. **Give every base edge an expiry position.** A random permutation of the
   base. Only the order matters, never the value, so a permutation carries
   exactly as much information as a random timestamp and costs one shuffle
   instead of a sort.

3. **Draw the arrival batch.** `--pct` of the base, from the second generator
   seed, differenced against the base so every arrival is genuinely new. This
   is `insert_batch`, unchanged from the insertion study, which is what keeps
   `--batch_gamma` meaningful here: the batch is still a selection out of a
   larger pool rather than a withheld half of the same list.

4. **Give every arrival a timestamp and cut into windows.** `stream_init`,
   unchanged. The time range is divided into `--windows` equal intervals and
   the edges of one interval form one window, so window sizes vary with the
   arrival model rather than being forced equal.

5. **Run the windows.** Window `j` removes as many edges from the front of the
   base permutation as it inserts, expiring first and admitting second, in the
   order the paper's sentence gives them. The live edge count is therefore
   constant from window 0 to the end. Whether the two halves are one call or
   two is not ours to choose; see below.

6. **Stop when the batch is exhausted.** At `--pct 100` the base has drained
   completely and the live graph is the arrival batch alone, which is their
   end state. At 10 or 40 it ends as a mixture.

### Why the two sides are equal by count, not by timestamp

The base's permutation sets the order of expiry and nothing else. Expiring
"everything at timestamp 0" would make the two sides unequal, because the
number of base edges sharing a timestamp has nothing to do with the number of
arrivals in a window. So a window takes its own arrival count and removes
that many edges from the front of the permutation. The counts match by
construction and the live total cannot drift.

### Every deletion removes an edge that is present

Cumulative arrivals never exceed the base size for `--pct` up to 100, so the
expiry front never runs past the end of the base and never has to reach into
edges the pipeline itself inserted. There are no missing deletions in this
protocol, which is why the deletion study's `misses` mix has no role here.
A deletion that reports nothing removed is a defect, not a draw artifact.

### Only two of the seven can fuse, and that is a result

A fused slide needs an API that takes both halves. We went through each
system's own entry points rather than guessing:

| baseline | insert | delete | one call |
|---|---|---|---|
| LANCE | `molt_insert_edges` | `molt_delete_edges` | no |
| GPMA | `update_gpma(keys, 1)` | `update_gpma(keys, VALUE_NONE)` | **yes** |
| LPMA | `update_rpma(keys, 1, ...)` | `update_rpma(keys, VALUE_NONE, ...)` | **yes** |
| Hornet | `insert(BatchUpdate&, ...)` | `erase(BatchUpdate&, ...)` | no |
| cuSTINGER | `edgeInsertions(BatchUpdate&, ...)` | `edgeDeletions(BatchUpdate&)` | no |
| faimGraph | `receiveEdgeUpdates` + `edgeInsertion()` | `receiveEdgeUpdates` + `edgeDeletion()` | no |
| Gunrock | `InsertEdgesBatch` | `DeleteEdgesBatch` | no |

For a PMA a deletion is not a separate operation: it is an update whose value
is the empty value, so one key array with `1` beside the arrivals and
`VALUE_NONE` beside the expirations is the whole slide. That is why the two
PMAs can be measured exactly as their paper measures them and the other five
cannot, and it is why `update_ms` is the column that compares and `insert_ms`
and `delete_ms` are `-1` wherever the call does not split.

`--fuses "1 0"` runs the two PMAs both ways on the same payloads, so what the
fusion is worth is a number rather than an argument. The other five ignore the
flag, because a second pass would re-measure the same two calls.

---

## What is theirs and what is ours

| | PVLDB 11(1):107-120 | here |
|---|---|---|
| update | delete expired + insert arrived, fused | same, fused on the two systems whose API takes both halves and two timed calls on the five that do not |
| live edge count | fixed | same |
| expiry order | oldest-first | same |
| base graph | first half of the edge list by timestamp | the whole R-MAT graph, with the arrivals a separate second-seed draw |
| arrival order | random, one model | **I1 and I2**, two models |
| slide size | a fixed edge count | a percentage, cut into equal time intervals |
| windows | stream size / slide size, so 5000, 500 and 50 at 0.01%, 0.1% and 1%; the demo uses 100 | `--windows`, with a row each |
| reported | the **average** over slides | one row per window, plus the average |
| timing | one fused number | the fused number on GPMA and LPMA, and `--fuses 0` to get the two halves out of those same two systems |
| deletion | logical, the slot marked and the allocation kept | same, since every one of the seven does it that way |
| overlap of update and analytics | Figure 11 only, and GPMA+ only | not replicated |

### The expansion is the arrival model, and only that

The protocol above is theirs. What we add is that the arrival timestamps come
from the insertion study's two configurations rather than from one unnamed
random draw:

```
I1   --stream_order uniform --stream_hot 0 --batch_gamma 1
I2   --stream_order bursty --stream_shape alternating --stream_hot 3 --batch_gamma 1.5
```

**I1 is their case.** Uniform arrival, no order structure, no hub weighting.
It is the configuration their "we randomly set the timestamps" describes, and
it is the comparison point.

**I2 is the expansion.** A vertex wakes at a random time and its edges arrive
together, the windows alternate hot and quiet at roughly 4:1, and the batch
itself leans on high-degree majors through `(degree + 1)^0.5`. None of the
three has a counterpart in their paper.

These are the same two cells the insertion study runs, with the same flags and
the same meaning, so an update row and an insertion row at the same scale,
percentage and window count differ only by the expiry.

### Why a percentage and not a fixed count

Their slide is an edge count and their window count falls out of it. A count
is not comparable across scales, since 1M edges is 1.6% of scale 22 and 0.2%
of scale 25, so the same number means a different fraction of the structure at
every point on the ladder. `--pcts` with `--windows` fixes the fraction and
lets the window count be stated, which is what makes a row at scale 22
comparable with a row at scale 25. The cost is that our window sizes vary
slightly even at I1, which their fixed-count slide does not: at scale 22, 10%,
six windows, I1 produced 1,067,900 / 1,069,598 / 1,067,747 / 1,068,770 /
1,071,642 / 1,069,532 against a predicted 1,069,198, a maximum deviation of
0.23%.

---

## Reproducing it

Build the tree first. NOTE 2026-10-02: this runner used to compile its own
seven targets and was the only one that did. It no longer builds anything,
because a touched header under `src/` invalidates `libcugraph` and the sweep
then spent its first half hour linking a library instead of measuring.

```bash
cd dynamic_datastructure_baselines/LANCE
./build.sh libcugraph
```

Then:

```bash
cd figure_script/update/update_sliding_window
export LANCE_CONTAINER=<your container>   # optional; overrides the default
./run_update.sh --figure 2                 # exactly Figure 2, both arrivals
./run_update.sh --figure 2 --windows 50    # one slide size out of the three
./run_update.sh --figure 2 --scales 22     # the preset, narrowed
./run_update.sh --figure 2 --only "MOLT HORNET" --scales 22
./run_update.sh                            # the full grid
./run_update.sh --scales 25
./run_update.sh --pcts "10 40 80 100"
./run_update.sh --arrivals I2
./run_update.sh --fuses "1 0" --only "GPMA LPMA"
./run_update.sh --only MOLT
./run_update.sh --graphs <datasets dir>    # R-MAT, then every file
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

Same map as the lookup and deletion studies, so the `insert_ms` columns of all
three are comparable.

`--only` overrides the grouping and spreads instead: the first named baseline
gets device 0, the second device 1, and so on, so `--only "MOLT HORNET"` runs
both at the same time rather than serialising them on device 0. A name that is
not in the table above is refused rather than silently skipped.

Every LANCE run goes through

```
LANCE_FLAGS="--inline_low_degree 1 --partition 1 --iceberg 1 --sector 1 --deep_levels 1 --rmm_pool"
```

and a timing taken without them is void. The flags are echoed
into the `note` field of every row, so a log can be checked rather than
trusted.

`--pct 100` is on the ladder here and is not on the insertion study's, because
it is the only point at which the base drains completely and the end state
matches theirs.

---

## What a row says

One `UPDATE` line per baseline, graph, percentage and window.

| field | meaning |
|---|---|
| `window_E` | arrivals in this window, which is also the number expired |
| `live_E` | edges live after the window; constant by construction, and a row where it moves is a defect |
| `update_ms` | the slide: the fused call where there is one, otherwise the two timed calls summed |
| `insert_ms`, `delete_ms` | the two halves, or `-1` when the call cannot be split |
| `fused` | 1 when one call carried the slide, 0 when two did |
| `drift` | `live_E - base_E`, which must be 0; `ok` requires it |
| `removed`, `expect_removed`, `wrong` | the correctness gate, counted outside the timer |
| `freed_GiB` | key-slot capacity handed back to future insertions, never memory released |
| `window_pct`, `period`, `distinct_srcs`, `edges_per_src`, `top_src_share` | what the arrival model actually put in this window, so I1 and I2 are verifiable from the output rather than asserted by the flag |

`update_Medges_per_s` and `ns_per_edge` divide by `insert_E + delete_E`, not by
the arrivals alone, because a slide does both and charging it only for what it
admitted would double the apparent rate of every system here.

### Every deletion is logical, so the question is reuse and not release

None of the seven returns a byte to the driver when an edge is removed. All
seven mark the slot and keep the allocation, so a sliding window cannot make
any of them give memory back and there is nothing to measure in that
direction.

What they do not agree on is whether the marked slot is available to a later
insertion, and that is three different policies:

| baseline | on delete | is the space reusable |
|---|---|---|
| LANCE | writes `molt_slot_erased` | yes; `molt_claim_in_level` CASes against whichever empty value it read, so an erased slot is claimed like a never-used one |
| GPMA, LPMA | writes `VALUE_NONE` and leaves the key | yes, but only once a rebalance evicts the pair |
| faimGraph | `d_page_queue.enqueue` of the page index | yes; an emptied page goes back on its own free list |
| Hornet | `BitTree::remove(offset)` clears the bit | yes; the block returns to its `BlockArray`, which stays allocated |
| cuSTINGER | `dst[e] = DELETION_MARKER`, then a compaction sweep | yes, inside the block; the block itself stays allocated |
| Gunrock | tombstone, deliberately never reused | **no** |

Gunrock is the only one that declines, and it says so: "Tombstones are
disregarded in edge insertion (as if that particular location is not empty)
... not overwriting tombstones results in faster insertion rates ... at the
expense of having unused memory locations" (IPDPS 2020).

GPMA's reuse is also explicitly a discount in their own text, which is worth
knowing when reading their update rate:

> in the sliding window models where the numbers of insertions and deletions
> are often equal, the lazy deletions can be performed via marking the
> location as deleted without triggering the density maintenance and recycling
> for new insertions.

So a GPMA deletion there is a mark rather than a rebalance, and the slot it
frees subsidises a later insertion.

`freed_GiB` on the row is key-slot capacity handed back to future insertions,
never memory returned to the driver, and it is reported for exactly this
reason.

---

## What this study does not replicate

**The asynchronous pipeline.** Figure 2 and Figure 11 overlap PCIe transfer
with GPU compute across two CUDA streams: the update runs on the device while
the previous results and the next query batch cross the bus. It is not
concurrent read and write of the structure, since the update is in step 2 and
the analytics in step 3. Figure 11 is GPMA+ only, with no baseline in it, so
the overlap is their framework's feature and was never part of their
comparison either.

**Their analytics.** Figures 8, 9 and 10 stack an update segment and a BFS,
connected-component or PageRank segment as separate additive costs. Those
belong to `../../PageRank` and `../../triangle_count`, not here.

**Averaging over slides.** They report one average per configuration. We keep
a row per window and let the average be computed from it, because the window
axis is where depth and fragmentation show up and an average erases it.

---

## Status

Written and not yet built, so not yet run. Nothing in `results/` and nothing
in `figures/`.

What exists: `run_update.sh`, `update_report.h`, the seven
`<baseline>_update_bench.cu`, their CMake targets including
`GUNROCK_BIGPOOL_UPDATE_BENCH`, and the `--fuse` flag in `bench_args.h`.

### The expiry plan is the deletion study's, not a new one

`delete_init(DeleteFrom::base, QueryMix::hits, lag 0)` already produces exactly
this protocol's expiry: a shuffled slice of the base, laid out on the stream's
own window boundaries, so plan window `j` has the same size as arrival window
`j` and no base edge is expired twice. So no new `graph_source` entry point was
needed, and the update benches read the plan through the same
`delete_window(source, w)` the deletion benches use.

`--delete_from`, `--delete_mix` and `--delete_lag` are the deletion study's
axes and none of them is read here. Each would break the protocol: a batch draw
would expire an edge the pipeline inserted, a miss mix would make a deletion
remove nothing, and a lag would let the live count drift. They are forced.

The benches also refuse to run when the cumulative arrivals exceed the base,
since the expiry would wrap and remove an edge twice. `--pcts 100` is the
maximum and the error states it.

### `--pct 100` on R-MAT needed a change to the batch draw

`insert_batch` used to build the arrival pool from **one** pass of the second
generator seed, canonicalized and then differenced against the base, on the
assumption that a stream the size of the whole base always leaves enough. It
does not: both streams are R-MAT with the same `a`, `b` and `c`, so they
overlap heavily and the survivors fall short at a large fraction. The old code
then took `min(want, pool)` and reported the smaller `batch_E` with no
warning, which made a short batch indistinguishable from an intended one and
could already have affected `--pct 80`.

It now loops over seeds the way the real-world file path already loops over
rounds. Each pass generates, canonicalizes, differences against the base, and
appends; the accumulator is re-canonicalized so a pair two passes both
produced is kept once and stays a valid subtrahend for the next pass. The loop
ends when the pool is full, and a pass that adds nothing new aborts with the
counts, since a stationary draw that accepted nothing will accept nothing
again.

A short batch is also a hard error now. `insert_batch` refuses to return fewer
than `want` edges rather than reporting a batch nobody asked for.

One consequence worth stating: at `--pct 100` the pool equals what is wanted,
so `--batch_gamma` necessarily degenerates to the uniform shuffle. Every edge
is in the batch, so there is nothing left for a hub weighting to select. I2
at 100% therefore differs from I1 only in arrival order and shape, not in
batch composition.

Not yet measured: how many passes 80% and 100% actually need, and what that
costs in time and in peak memory at scale 25.
