# Archived: every insertion result taken before the batch was shuffled

These are the 0.1% to 80% insertion results as of 2026-09-27, archived
because the batch they were measured against was not a sample of the graph.

## Why they were retired

`graph_source::insert_batch` canonicalises the batch, which sorts it by
`(src, dst)`, and then returned the first `want` edges of that sorted array.
A prefix of a source-sorted list is every edge belonging to the
lowest-numbered sources, so a fractional batch landed on a narrow contiguous
slice of the vertex ID space instead of being spread across the graph.

Measured with `BATCH_PROFILE --rmat_scale 22`, before and after the fix:

| batch | distinct sources before | after | coverage before | after |
|---|---|---|---|---|
| 0.1% | 2,446 | 50,552 | 0.06% | 1.21% |
| 1% | 19,140 | 286,358 | 0.46% | 6.83% |
| 10% | 189,452 | 1,008,892 | 4.52% | 24.05% |
| 20% | 372,222 | 1,343,566 | 8.87% | 32.03% |
| 40% | 755,284 | 1,718,143 | 18.01% | 40.96% |
| 80% | 1,598,571 | 2,114,687 | 38.11% | 50.42% |

A 1% batch touched 19,140 of 4.2M vertices, spanning sources 7 to 22,059.
Every new edge piled onto the same few adjacency lists, which is close to a
worst case for per-vertex locking and for reallocation, and is not the
workload the experiment intended to measure. It also does not match the
survey this study compares against (PVLDB 18(3):599-612), whose batches are
cuts of a randomly-timestamped stream and are therefore spread over the whole
vertex set.

The fix shuffles the differenced batch before any prefix is taken, so a
fraction is a uniform random sample of it.

## What is still valid in here

The **memory** columns. `delta_MiB`, `total_MiB` and `total_B_per_edge`
depend on how many edges land, not on which vertices they land on, and the
batch sizes are unchanged.

The **timings** are not valid for the intended workload and are superseded.

## What produced them

| log | baseline |
|---|---|
| `sweep_20260926_204519.log` | Hornet, cuStinger, GPMA, LPMA |
| `sweep_20260927_014635.log` | LANCE, RMM pool, device 0 |
| `sweep_20260927_014637.log` | Gunrock, shipped 1 GiB slab pool |
| `sweep_20260927_021853.log` | Gunrock, 2 GiB slab pool, the cells the shipped pool cannot do |
| `sweep_20260927_021855.log` | faimGraph, VERTEXCENTRICSORTED, 600s cap |

`logs/superseded/` and `logs/cross_check_gpu0/` carry their own READMEs.
