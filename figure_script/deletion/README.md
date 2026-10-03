# Deletion through an insertion pipeline

Seven GPU dynamic graph structures, one protocol, one row per window per
structure. Companion to `../lookup/lookup_after_insertion`: same container,
same edge list, same window plan, same build. What differs is that each
window also removes a set of edges, on its own clock.

## Paper figures produced here

### Figure 7. Tombstone reuse

**NOTE 2026-10-01: NOT IMPLEMENTED, AND DELIBERATELY SO.** There is no
`--figure 7` in `run_deletion.sh` and nothing below has been measured. This
section records the design while the rest of the figures are being closed, so
that whoever picks it up does not have to rederive it. Nothing in `results/`
is affected.

**Measures.** How much of a deleted edge comes back. Not how much memory is
returned to the driver, because the answer to that is none, for all seven and
for LANCE as well: every one of these designs deletes logically. The question
is whether the slot a tombstone occupies can be claimed by a later insertion,
and that is a result rather than a footnote, which is why `freed_GiB` is
already a column and why the table further down says what it means for each
baseline.

**The delete half costs nothing anywhere; the reinsert half is the figure.**
Plot resident memory against the live edge count while the graph is held at a
fixed size. A structure that refills tombstoned slots stays flat. One that
appends climbs, and the gap between the two curves is exactly the space the
tombstones are holding.

**Three readings, not one.** Memory says whether the slot came back.
Insertion time says whether finding it was cheaper or more expensive than
appending a fresh one, which is the opposite trade and is Gunrock's stated
reason for ignoring tombstones. And a lookup after the reinsert says what the
tombstones cost a reader: a slot that is never reused is still on the search
path, so it can cost nothing in memory and still cost every probe.

**It may need no new run.** At `--lags 1` this pipeline already inserts into a
structure that is carrying the previous window's tombstones, the live edge
count is already held near constant, and every `DELETION` row already carries
`total_MiB`, `freed_GiB` and `live_E`. If that is enough, Figure 7 is a reader
over the logs already in `logs/`, the way Figure 5 is a reader over Figure 2's.
Check that before writing a new protocol. What a purpose-built run would add
is a clean separation of the phases, deleting a whole batch and then
reinserting the same count, so the reinsert is not entangled with the next
window's arrivals.

---

## What one run does

```
build the base graph from the whole edge list        (untimed)
cut a batch of NEW edges into W time windows         (untimed)

for w in 0 .. W + lag - 1:
    insert window w                                   -> insert_ms
    delete the set planned for window w - lag         -> delete_ms
    look every edge of that set up again              (untimed, the gate)
    emit one DELETION line
```

The last `lag` windows insert nothing and only drain, so the run ends with
the graph shrinking rather than stopping mid-stream.

## Why the two clocks are separate and never fused

Every published number for these systems folds deletion into an "update".
The PMA paper (PVLDB 11(1):107-120) reports one figure per slide of its
sliding window; the 2025 survey (PVLDB 18(3):599-612) reports one throughput
per batch. Both are the sum of an insert and a delete, so neither says what a
deletion costs on its own.

Each row carries `insert_ms` and `delete_ms` as separate fields, plus a
derived `update_ms` that is simply their sum. The isolated number and the
number comparable with prior work both come out of the same run, and the
reader can never mistake one for the other.

## Why the lag exists, and the locality question it answers

The obvious protocol is to insert window `w` and then delete window `w`.
That protocol measures recency, not deletion. A key just inserted sits
exactly where the INSERT put it, and that is a different place in each
family:

| family | where a just-inserted edge sits | so lag 0 is |
|---|---|---|
| hash (LANCE, Gunrock) | shortest probe in its bucket | best case |
| adjacency list (Hornet, cuSTINGER, faimGraph) | far end of the list | worst case, since the delete scan starts at index 0 |
| PMA (GPMA, LPMA) | wherever the last rebalance left it | neither |

It is also still warm in cache, and it means the graph returns to the base
size after every window, so depth never accumulates and the window axis
measures nothing.

`--lags 1` fixes all of that at no cost in complexity. It breaks the recency
alignment, leaves the graph growing by one window's worth so depth still
accumulates, and leaves the final window a pure drain. It is the minimal form
of the sliding window the PMA paper uses. `--lags 0` is the same harness with
one flag changed, so the hot case stays on the record rather than being
argued about.

## Which edges are removed, and why that is an axis

A base edge sits where the BUILD put it; a batch edge sits where an INSERT
put it. Those are different places in all seven structures, so the source of
the removal set is part of the workload rather than a detail.

| `--froms` | the set is |
|---|---|
| `batch` | exactly the edges insertion window `j` added |
| `base` | a slice of a shuffled permutation of the base edge list, sized like insertion window `j` |
| `mixed` | alternating, so one window covers both populations |

The base draw is shuffled rather than sliced from the front because the base
list is canonically sorted, and consecutive slices of a sorted list would
measure locality the workload never has.

**On a real-world file only the `base` draw removes real edges.**
`insert_batch` synthesises its pairs from the file's degree distribution, so
the batch is not in the dataset. That is stated here rather than left for the
reader to discover from a number.

## Hits, misses, and why the miss column is not optional

| `--mixes` | the set is |
|---|---|
| `hits` | edges present in the graph when their window runs |
| `misses` | pairs screened absent from the base **and** the whole batch |
| `mixed` | 50/50, interleaved |

Misses overwrite slots rather than being appended, so a window's size is the
same whatever the mix and the insert and delete volumes stay matched.

Gunrock's own paper (IPDPS 2020) deletes randomly generated pairs and says of
its own numbers that "the true number of deleted edges is much lower than the
number of randomly generated edges, hence resulting in less work in general".
A deletion rate measured that way is partly a measure of how often the draw
missed, and the miss rate varies per dataset. Here the mix is set, stated and
checked.

Misses are also where the scanning baselines are worst: an adjacency walk
exits early on a hit and pays the whole degree on a miss.

## No edge is removed twice

The windows are disjoint slices of one plan built before the pipeline starts.
A `hits` entry is present when its window runs and absent afterwards, and the
expected answer is fixed in advance, exactly as the lookup study's query
answers are.

## The correctness gate

Two independent checks per window, both outside the timer.

1. `removed` against `expect_removed`. A structure that reports removing a
   pair screened absent from the base and the whole batch has removed
   something it invented.
2. Every edge of the window is looked up again and none may be found.
   `still_present` counts the survivors.

`wrong` is the sum of the two disagreements and `ok` is `wrong == 0`. The
second check is the one a tombstone design owes the reader: a slot that still
ends a probe early would keep the right count and lose a **different** key.

Four of the seven report no removal count, so the count is read from the
structure's own accounting rather than assumed:

| baseline | delete API | `removed` comes from |
|---|---|---|
| LANCE | `molt_delete_edges` | its return value |
| Hornet | `HornetGraph::erase(batch, dedup)` | `nE()` before minus after |
| cuSTINGER | `cuStinger::edgeDeletions(batch)` | `getNumberEdgesUsed()` before minus after |
| faimGraph | `faimGraph::edgeDeletion()` | sum of `vertices[].neighbours` before minus after |
| Gunrock | `DeleteEdgesBatch(pairs, n, dbl)` | sum of `d_edges_per_node` before minus after |
| GPMA | `update_gpma(g, keys, VALUE_NONE)` | its own descent, run before and after |
| LPMA | `update_rpma(r, keys, VALUE_NONE, ...)` | its own descent, run before and after |

GPMA and LPMA have **no delete function**. Deletion is an update whose value
is the empty value, which means their insert and their delete are literally
the same call with a different payload. Gunrock's delete is real only because
this bench is weighted: the unweighted `slabhash_graph_set.cuh` version has a
body of `return cudaSuccess`.

## What `freed_GiB` means, and why it differs per baseline

None of the seven returns memory to the driver on a delete. What differs is
whether the freed slot comes back, and that is a result rather than a
footnote.

| baseline | reuse | `freed_GiB` is |
|---|---|---|
| LANCE | yes, immediately | erased key slots, which the next insert can claim |
| Hornet | yes | vid_t slots, compacted and possibly shrunk |
| cuSTINGER | yes | vertexId_t slots, swap-with-last |
| faimGraph | yes, whole pages | capacity returned to `d_page_queue` |
| GPMA, LPMA | only at the next rebalance | slot capacity a rebalance can reclaim |
| Gunrock | **no** | 0 |

Gunrock is deliberate about this: "tombstones are disregarded in edge
insertion ... results in faster insertion rates ... at the expense of having
unused memory locations". That is the opposite trade to LANCE, and it is why
`total_MiB` is reported beside `freed_GiB` in every row.

## Hot and quiet periods

`--hot X` bends the timestamp model that cuts the batch into windows. `0`
gives near-equal windows; higher concentrates the mass into the early
windows, so some windows are bursts and others are quiet. The deletion plan
rides the same cut, so a hot window deletes as much as it inserts.

## Which edges land together: `--order`

`--hot` decides HOW MANY edges a window gets. It says nothing about WHOSE
edges they are, and that second question is what decides how many buckets,
blocks or segments one window has to open, and under `--delete_from batch`
it also decides how clustered the removal is. `--order` is that second knob
and the two are independent.

| order | how a timestamp is drawn | what a window looks like |
| --- | --- | --- |
| `uniform` (default) | every edge gets its own independent random time | a uniformly random subset of the batch; consecutive edges share almost no endpoint |
| `bursty` | every VERTEX wakes at a random time, and an edge arrives when the earlier of its two endpoints wakes | a few vertices deliver many edges at once, so a hub that wakes early hands over its whole neighbourhood inside one window |

`uniform` is a shuffle, and it is the order every published measurement of
these seven systems was taken under. It is also the order a real feed never
has: arrivals are correlated, the same vertex fires repeatedly within a short
span, and a community grows together. `bursty` is that shape, built from the
only correlation a plain edge list can support, which is the endpoints
themselves. None of our seven real-world files carries a time column, so for
them the order has to be synthesised either way.

The wake time is passed through the Beta(1,2) CDF before it is used. Taking
the minimum of two uniform draws biases it towards zero, and without that
correction `bursty` would quietly pile edges into the early windows and read
as a hot period nobody asked for. With it, `--order bursty --hot 0` still
gives near-equal windows, so the two knobs can be moved one at a time.

This matters most for the scan mechanisms. A bursty window concentrates its
deletions on few majors, so Hornet, cuSTINGER and faimGraph scan a short list
of long adjacencies instead of a long list of short ones, and that is a
different amount of work for the same number of removals.

## Which edges are in the batch at all: `--batch_gamma`

`--order` changes WHEN an edge arrives. It does not change which edges exist,
so a vertex's final degree is identical under `uniform` and `bursty`.
`--batch_gamma` is the knob that changes the batch itself, and under
`--delete_from batch` it therefore changes what is removed as well.

Both batch draws give a vertex new edges in proportion to the edges it
already holds. That is one specific workload, and a real burst is not spread
over the whole degree distribution: a few vertices take almost all of it.

The batch is built by taking `want` edges out of a candidate pool, and that
selection is a uniform shuffle followed by a prefix. `--batch_gamma G`
replaces the shuffle key with

```
k = u^(1/w),   u uniform on (0,1],   w = (base_out_degree(major) + 1)^(G - 1)
```

and keeps the `want` largest keys. That is weighted sampling without
replacement with weight `w`, by Efraimidis and Spirakis. At `G = 1` the weight
is 1 and the key is just `u`, so the selection is a uniform random subset,
which is exactly what the shuffle already did. Raising `G` pulls the batch
toward high-degree majors continuously, with no jump at 1. It is the same
selection for R-MAT and for the real-world files, because both already produce
a pool and both have a base degree. `G <= 1` takes the existing path
untouched, so nothing already measured moves.

Every run emits one `BATCH` line carrying `gamma`, `batch_E` and
`top1_share`, the share of the batch whose major sits in the top 1% of
vertices by BASE out-degree, a set fixed before the batch is drawn. Measured,
R-MAT scale 22, 10% batch: 0.4697 at `G = 1`, 0.6161 at 1.2, 0.7919 at 1.5,
0.9385 at 2.0, 0.9946 at 3.0. The batch size does not move with `G`; only who
receives it does.

This is the knob that separates the three deletion mechanisms hardest. A
concentrated batch removed with `--delete_from batch` means a few very long
adjacencies are being cut, which is a scan cost for Hornet, cuSTINGER and
faimGraph and nothing in particular for a probe.

## Every row says what was in its window

Neither knob is visible in a time, so neither has to be taken on trust. Each
`DELETION` line carries the contents of its own window, measured outside both
clocks and identical across the seven baselines because they all read the same
stream:

| column | what it is for |
| --- | --- |
| `window_E`, `window_pct` | the stream window's size and its share of the batch. At `--hot 0` every `window_pct` sits near `100/N`; the SPREAD of this column is the hot/quiet split |
| `period` | `hot` when the window holds more than the mean window, `quiet` otherwise. A plain threshold rather than a quantile, so it means the same thing at every `N` and can be checked by hand against `window_pct` |
| `distinct_srcs`, `edges_per_src` | distinct majors in the window, and edges per major. This is the burst evidence: a shuffle sits just above the graph's mean out-degree per window because almost every edge brings a major of its own, and `bursty` rises above it |
| `top_src_share` | the busiest major's share of the window, which catches one hub dumping its neighbourhood even when the mean barely moves |

`window_E` is the stream window and `delete_E` is the removal set, so during
the `lag` windows at the end `insert_E` is 0 while `window_E` still reports
what the cut held.

Measured, R-MAT scale 22, 10% batch, 5 windows, `--hot 0`:

| order | `edges_per_src` across the five windows | `top_src_share` |
| --- | --- | --- |
| `uniform` | 2.910, 2.917, 2.913, 2.916, 2.915 | 0.0005 to 0.0006 |
| `bursty` | 3.404, 3.505, 3.611, 3.773, 4.122 | 0.0007 to 0.0013 |

`uniform` is flat, which is what a shuffle has to be: every window is the same
random subset of the same graph. `bursty` is both higher and rising, because
the hubs have the most edges and so the windows that keep arriving late are
the ones left holding a shrinking set of busier majors.

## Running it

Build the tree first. NOTE 2026-10-02: the runner used to compile its seven
targets and no longer does. It measures what is on disk, so that a sweep
cannot quietly become a build:

```
cd dynamic_datastructure_baselines/LANCE
./build.sh libcugraph
```

Then:

```
export LANCE_CONTAINER=<your container>   # optional; overrides the default
./run_deletion.sh                                  # scales 24 and 25, full grid
./run_deletion.sh --scales 24 --pcts "1 10"
./run_deletion.sh --froms batch --mixes hits --lags 1
./run_deletion.sh --lags "0 1"                     # hot case and sliding window
./run_deletion.sh --only MOLT
./run_deletion.sh --only "MOLT HORNET" --scales 24 # two baselines, a device each
./run_deletion.sh --graphs <dir of real-world edge lists>
./run_deletion.sh --graphs <dir> --scales ""       # datasets only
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

Runs happen inside the container, with a short
discarded warm-up per baseline because a cold GPU's clock ramp is a large
fraction of a few-millisecond measurement. Logs land in `logs/`, one file per
cell, each `DELETION`-prefixed line being one window.

## The row

```
DELETION baseline= graph= pct= w= n_windows= lag=
         V= base_E= insert_E= delete_E= live_E=
         insert_ms= index_ms= delete_ms= update_ms=
         removed= expect_removed= wrong= ok=
         freed_GiB= total_MiB= from= mix= mechanism=
         delete_Medges_per_s= ns_per_delete= note=
```

`mechanism` is `probe` (LANCE, Gunrock), `search` (GPMA, LPMA) or `scan`
(Hornet, cuSTINGER, faimGraph). `ns_per_delete` is the per-edge cost, which
is what the three mechanisms are compared on, since a window's wall time
depends on how large that window came out of the timestamp model.

A row with `ok=0` is a failure, not a slow result, and belongs out of the
tables rather than averaged into them.
