# Memory footprint after graph creation

MOLT against six GPU dynamic graph systems and a static cuGraph CSR
reference, measured as device bytes resident once the structure is built and
nothing has been inserted yet.

The six baselines are the ones evaluated in *Towards Sufficient
GPU-accelerated Dynamic Graph Management: Survey and Experiment* (Lin, Zou,
Su, PVLDB 18(3):599-612): cuSTINGER, Hornet, faimGraph, Gunrock, GPMA and
LPMA. SlabHash is deliberately **not** a row: it is a hash table, not a graph.
Gunrock is the system that builds a graph out of it, one table per vertex, and
Gunrock is what the survey measures.

---

## Reproducing it

```bash
cd figure_script/memory_footprint/memory_foot_print_graph_creation
./run_memory_footprint.sh                      # full sweep, s22..s27
./run_memory_footprint.sh --scales "22 24"     # a subset
./run_memory_footprint.sh --device 0           # which GPU the sweep owns
./run_memory_footprint.sh --baselines "MOLT"   # one structure instead of seven
./run_memory_footprint.sh --graphs /path/to/datasets   # real-world files
```

A full sweep runs for hours. Start it detached and it survives a lost
connection:

```bash
setsid nohup ./run_memory_footprint.sh --device 0 > /path/to/sweep.out 2>&1 </dev/null & disown
```

The script builds and runs everything, writes `logs/sweep_<timestamp>.log`,
and then calls `make_tables.py` to regenerate `results/`. Nothing there is
written by hand.

`make_tables.py` can be re-run on its own at any time, since it only parses
`logs/`. It writes `results.tsv`, which keeps every row from every log
including superseded ones, and `resolved.tsv`, which holds the one row per
cell the tables report. The figure reads only `resolved.tsv`, so it cannot
disagree with the table:

```bash
python3 make_tables.py .
python3 figures/plot_inflation.py
```

### Environment

Everything runs inside the project container. Nothing here builds on the host.

| | |
|---|---|
| container | `condaforge/miniforge3:latest`; the name is yours, exported as `LANCE_CONTAINER` |
| image | `condaforge/miniforge3:latest` |
| mount | the repository root at the identical path inside, so every path in this README is valid on both sides |
| conda env | `ppopp-dynamic-graph`, a clone of `dynamic-graph` made for this study so the Hornet-era environment stays untouched |
| toolchain | nvcc 12.9.86, gcc 14.4.0 (conda-forge) |
| GPU | device 6, NVIDIA RTX PRO 6000 Blackwell Server Edition, 97,887 MiB, 188 SMs |
| build dir | `IPDPS/dynamic_datastructure_baselines/LANCE/cpp/build` |
| generator | Ninja, `-DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=ON` |

The exact commands, which the script issues:

```bash
# configure and build
docker exec -e CUDA_VISIBLE_DEVICES=6 "$LANCE_CONTAINER" bash -lc '
  source /opt/conda/etc/profile.d/conda.sh && conda activate ppopp-dynamic-graph
  cd <repo>/dynamic_datastructure_baselines/LANCE/cpp/build
  cmake .. -GNinja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=ON
  ninja -j32 MOLT_FOOTPRINT_BENCH HORNET_FOOTPRINT_BENCH CUSTINGER_FOOTPRINT_BENCH \
             FAIMGRAPH_FOOTPRINT_BENCH GUNROCK_FOOTPRINT_BENCH \
             GPMA_FOOTPRINT_BENCH LPMA_FOOTPRINT_BENCH'

# one case
docker exec -e CUDA_VISIBLE_DEVICES=6 "$LANCE_CONTAINER" bash -lc '
  source /opt/conda/etc/profile.d/conda.sh && conda activate ppopp-dynamic-graph
  cd <repo>/dynamic_datastructure_baselines/LANCE/cpp/build
  export LD_PRELOAD=$PWD/libcugraph.so
  ./MOLT_FOOTPRINT_BENCH --rmat_scale 24 --rmat_edge_factor 16'
```

**`LD_PRELOAD` is not optional.** The conda environment carries an unrelated
`libcugraph.so` with the same soname. Without the preload the benchmarks bind
to that one and either fail to resolve MOLT's symbols or silently measure the
wrong library.

### Benchmark command line

Every binary accepts the same flags (`LANCE/cpp/tests/benchmarks/bench_args.h`):

```
--rmat_scale N        R-MAT with 2^N vertices        (default 22)
--rmat_edge_factor N  edges per vertex               (default 16)
--file PATH           a real-world graph instead
--device N            CUDA device ordinal            (default 0)
--symmetrize          add the reverse of every edge before deduplicating
```

Gunrock alone reads two environment variables, both documented in its source:
`GUNROCK_LOAD_FACTOR` (default 0.7) and `GUNROCK_INSERT_BATCH` (default: one
batch for the whole graph, as its own driver does).

---

### Partition and iceberg are on

Both default to false in `create_molt_graph_from_edgelist` and both are
turned on here. Measured at scale 22 with a 10% insertion batch:

| partition | iceberg | memory added | B/edge | fill | insert |
|---|---|---|---|---|---|
| 0 | 0 | 68.0 MiB | 6.746 | 0.711 | 7.9 ms |
| 1 | 0 | 59.4 MiB | 6.410 | 0.763 | 16.1 ms |
| 1 | 1 | **47.4 MiB** | **6.231** | **0.790** | 16.7 ms |

With partition off, `molt_shape` gives every multi-leaf vertex a tree of
leaves with internal nodes above them. With it on those vertices are hashed
instead. Only the multi-leaf case is partitioned, which is degree above
`max_slots = 32`, because a height-1 vertex has no index to remove and
hashing it would buy nothing.

**iceberg does nothing unless partition is on.** It selects
`molt_level_slack`, 1 rather than 2, halving the provisioning of each new
level, and that function is reached only from `molt_level_buckets`, whose
only caller is the partitioned insert path. Toggling iceberg with partition
off produces byte-identical output, which is how this was found.

The cost is insertion time, roughly 2x, and nearly all of it comes from
partition rather than from iceberg.

---

## What is being measured

### The graph

Every baseline receives **the same edge list**, produced once and handed out
as plain pointers by `LANCE/cpp/tests/utilities/graph_source.{h,cu}`. R-MAT
uses cuGraph's parameters (a=0.57, b=c=0.19, seed 0) generated in the eight
chunks from one RngState that cuGraph's own `Rmat_Usecase` uses, so the edge
list matches every earlier MOLT measurement. The list is then put through one
canonical pass: drop self loops, sort by (src, dst), deduplicate.

This matters. Each of these projects ships its own reader, and they disagree:
some drop self loops, some keep duplicates, some renumber. A footprint
measured through each project's own reader is not a comparison of data
structures. Replacing the readers is the whole point of the harness.

Real-world files need no preparation. The loader detects Matrix Market, SNAP
edge lists, temporal edge lists with a timestamp column, and gzip from the
file's content rather than its extension.

### Three byte counts, not one

| column | meaning |
|---|---|
| `used` | what the structure says it holds: slots containing a key, plus its index. The number a paper's model predicts. |
| `reserved` | what it asked its allocator for, including growth slack. Hornet's power-of-two block rounding and a PMA's density bound both live here, and both are real cost. |
| `device` | `cudaMemGetInfo` before and after. The only number the GPU agrees with, and the one quoted in the tables. |

A baseline that cannot honestly report `used` or `reserved` writes `-1` rather
than a guess. `device` is always available.

The `device` mark is taken **before** the builder's input copies are
allocated, not after, because those copies are moved into the builder and
freed inside it; a mark taken after them measures the structure minus the
input and reads negative at any real scale.

### Exactly how each row is measured

`device` is the same procedure in all eight rows: `footprint::device_used_bytes()`
is `cudaDeviceSynchronize` then `cudaMemGetInfo`, called once before the build
and once after, and the row reports the difference. That is why it is the only
column compared across baselines.

`used` and `reserved` are not one procedure. Three structures expose their own
accounting and are read; three cannot and are reconstructed from their
allocation policy. A number that is a model for one structure and a
measurement for another must not be put in the same table, which is why the
tables carry `device` alone.

| row | `used` | `reserved` |
|---|---|---|
| cuGraphCSR | closed form, `(V+1)*sizeof(edge_t) + E*sizeof(vertex_t)`. The CSR is exactly two arrays. | same number as `used`; a static CSR keeps no slack |
| MOLT | **read** from `graph.view().layout()`: units per size class times 32 B, plus the descriptor array | **read**, the chunks those units were carved from, so the gap is the partly filled last chunk of each class |
| Hornet | **computed**, `E*4 + V*20`, the edge array plus one `TypeList<degree_t, byte_t*, degree_t, degree_t>` vertex record, with zero slack by construction | **computed**, `1 << ceil_log2(degree)` edge slots per vertex summed, which is Hornet's own policy at `HornetInitialize.i.cuh:127` |
| cuStinger | **read**, `getNumberEdgesUsed()` times the per-edge bytes plus the vertex arrays | **read**, `getNumberEdgesAllocated()` on the same basis |
| faimGraph | **read**, `next_free_page` times the page size plus `V` vertex records | **read**, `memory_manager->total_memory`, the configured arena |
| Gunrock | **computed**, `live * (sizeof(VertexT) + sizeof(ValueT))`, 8 B per edge because its only working backend is weighted | **computed**, the 1 GiB `SlabAllocLight` pool plus 128 B per bucket plus the count arrays |
| GPMA, LPMA | **read**, live slots times slot bytes plus the row index | **read**, slot capacity on the same basis, so the density bound shows up here |

Hornet is the row to be most careful with. Its `BlockArrayManager` is a private
member of `gpu::Hornet` with no accessor and no iterator, so there is no way to
ask it what it allocated, and its `used` is therefore an idealised floor. At
s26 it is `1051922926*4 + 67108864*20` = 5293 MiB, which contains no allocator
slack at all. Reading it as a measurement makes Hornet look more compact than
MOLT, which the `device` column contradicts by a factor of 1.2 to 2.0.

### The pool allocator

**These binaries take no pool by default**, unlike `MOLT_BENCH`. A pool takes a
slab from the driver up front, so `cudaMemGetInfo` afterwards would report the
slab rather than the structure and the `device` column would read the same for
every baseline. Build times here are correspondingly slower than MOLT's
published ones, which is the price of making the bytes meaningful.

`MOLT_FOOTPRINT_BENCH --rmm_pool` turns one on anyway, for LANCE and for the
CSR reference beside it, and it stays honest by changing how `device` is
measured rather than what is reported: with the flag, both `before` and
`after` come from an RMM `statistics_resource_adaptor` wrapping the pool,
which counts the bytes the structure asked for rather than the bytes the pool
holds. The two settings agree, and the adaptor is the more precise of the two
because it is exact where `cudaMemGetInfo` rounds to the driver's granularity:

| s22, `--partition 1 --iceberg 1 --sector 1` | `device_MiB` | `build_ms` |
|---|---|---|
| MOLT, no pool | 390.000 | 74.6 |
| MOLT, `--rmm_pool` | 388.001 | 23.8 |
| cuGraphCSR, no pool | 280.000 | 31.9 |
| cuGraphCSR, `--rmm_pool` | 276.720 | 25.1 |

So the flag is how to separate allocator cost from build cost: it takes 3.1x
off LANCE's build without moving the footprint. The note on every line records
`rmm_pool=0` or `rmm_pool=1`, because the two settings measure `device`
differently and a line that does not say which is not interpretable. The other
six baselines do not use RMM for their own allocations, so the flag is LANCE
only and `run_memory_footprint.sh` does not pass it.

---

## What each cell means

### Unweighted everywhere except Gunrock

Gunrock cannot run unweighted. Its unweighted backend is a stub:
`SlabHashGraphSet::InsertEdgesBatch`, `DeleteEdgesBatch`, `BulkBuildFromCsr`
and `ToCsr` each consist of `return cudaSuccess;` with no work
(`slabhash_graph_set.cuh:52-100`), and `dynamic_graph_unweighted.cuh`'s
`InsertEdgesBatch` and `FromCsr` do the same. So only the weighted graph
exists, and Gunrock stores a `ValueT` beside every neighbour that no other
row does: its `used` is exactly 8 B per edge, a key plus a value, against
MOLT's 4. That is a property of the only working configuration, not a choice
made here, and Gunrock's per-edge figure should be read with it in mind.

### Gunrock is reported at two load factors

Buckets per vertex are `ceil(degree / (load_factor * 15))`, and every
per-vertex table draws overflow slabs from **one shared** `SlabAllocLight`
pool of 1.00 GiB (32 super blocks of 8,396,800 `uint32_t`).

At the default 0.7 the pool is exhausted from s26 on and the insert makes no
progress: measured, the GPU sits at 100% for over 20 minutes without
finishing. At 0.4 each vertex gets 1.75x the buckets, fewer keys collide, and
s26 completes in 3.2 s, at 1.35x the memory (s25 goes 13,084 to 17,726 MiB).

Two hypotheses were tested and one was ruled out. Batching the insert changes
nothing (s25: 1465 ms batched against 1620 ms as a single call, byte-identical
footprint), so the single billion-edge batch was not the cause; the pool was.
`GUNROCK_INSERT_BATCH` is kept so that this stays on the record.

### The failures are results, and all of them are out of memory

From the collapsed diagnostics in `logs/gaps.log`:

| | |
|---|---|
| cuStinger, s26 | aborts, exit 1 |
| GPMA, s26 | `std::bad_alloc: cudaErrorMemoryAllocation: out of memory`, exit 134 |
| LPMA, s26 | same, exit 134 |
| GPMA, s27 | exceeds the 180 s cap, exit 124 |
| LPMA, s27 | segfault after OOM, exit 139 |
| Gunrock, s27 | `CUDA error at slabhash_graph_base.cuh: out of memory`, exit 1, at both load factors |

These are not harness bugs. GPMA at 33 B/edge needs about 70 GB for s27's
2.1B edges before counting the source edge list, on a 97 GB card. The survey
reports the analogous thing, that "GPMA and cuSTINGER have trouble with large
graphs, throwing errors, or showing performance loss".

**One honest gap:** cuStinger was not attempted at s27 after aborting at s26.
That cell is untested, not known to fail.

### The 180 s cap

A cap, not a measurement. It is far above every structure that works at a
given scale (the slowest success anywhere is cuStinger's 10.3 s at s25) and
far below the structures that do not, so it separates them cleanly without
leaving the sweep hanging for hours.

---

## Baseline provenance and what was changed

All six live in `IPDPS/dynamic_datastructure_baselines/`. **Four of them are
byte-for-byte upstream**: `git status` is clean in `hornet`, `faimGraph`,
`cuStinger` and `gunrock`. A reviewer can diff them against upstream and find
nothing. Everything they needed was supplied from outside, in LANCE:

| baseline | what it needed, all outside its own source |
|---|---|
| Hornet | `<ostream>`, `<thrust/tuple.h>`, `<thrust/host_vector.h>`, a `thrust::identity` that CCCL 3 removed, `-DCUB_WRAPPER`, and `xlib::detail::cudaErrorHandler` defined in the bench |
| cuStinger | C++17 for that one target, since `stx-btree` uses `std::allocator::rebind` which C++20 removed; `-include cmath`; `update.cu` dropped, as moderngpu's segmented sort emits pre-Volta `shfl` that will not assemble and cuStinger already comments that sort out of its own path |
| faimGraph | `<thrust/scan.h>`, `<cfloat>`, and cuGraph's `-Werror` turned off for that target |
| Gunrock | includes only; its dynamic-graph kernels already use `__shfl_sync` and `__ballot_sync` |

**Two were modified, and every edit is annotated in place** with a
`MODIFIED FROM THE ORIGINAL` or `ADDED, NOT IN THE ORIGINAL` header giving the
reason, with the original code preserved verbatim in a comment. Fifteen such
annotations in `LPMA/rpma.cuh`, five in `gpma_demo/gpma.cuh`.

Both needed the same thing: their wide-node rebalance used CUDA Dynamic
Parallelism v1, calling `cudaDeviceSynchronize`, `cudaMalloc` and
`cub::DeviceScan` / `cub::DeviceRadixSort` **from inside a kernel**. CUDA 12.0
removed device-side `cudaDeviceSynchronize`, and CCCL 3 removed CUB's dynamic
parallelism support, so a device-wide CUB algorithm is unreachable from a
kernel by any route, tail launch included. The orchestration therefore moved
to the host, issuing the same child kernels with the same arguments in the
same order.

Only nodes wider than 1024 slots take that path; narrower ones already went to
`block_rebalancing_kernel`, one block per node, no dynamic parallelism,
untouched.

The performance consequence was measured rather than assumed:

- **GPMA** enters the wide path **once**, at level 19, width 8,388,608, with a
  single node, at both s22 and s24. There was no concurrency to lose, so it
  runs serially.
- **LPMA** enters it 29 times with up to 11,310 nodes, so its 16-way width is
  kept, one host thread per former block, each on **its own stream** with
  **pre-allocated CUB scratch**. Both details are load-bearing: on the host
  `cudaDeviceSynchronize` is a whole-device barrier rather than the one-thread
  wait it was on the device, and `cudaMalloc`/`cudaFree` are implicit
  device-wide syncs, so a first attempt that kept them was 2 to 3x *slower*
  than serial. With streams and hoisted scratch it is 322 ms at s22 against
  531 ms serial, the fastest of the three versions.

LPMA additionally needed `__shfl_down` to become `__shfl_down_sync` with an
explicit full mask in two counting kernels, since ptxas rejects the maskless
form for sm_70 and above, and the trailing scan in
`get_nbrlist_len_and_offset_kernel` split out to the host. That last one was
latently broken anyway: it ran after a device-wide sync of a grid it was
itself part of, so it was only correct for a single-block launch.

Footprint is byte-identical before and after all of this, in every run.

---

## Files here

| | |
|---|---|
| `run_memory_footprint.sh` | the script that produced everything in `results/` |
| `make_tables.py` | parses the `FOOTPRINT` lines out of `logs/` into `results/`. Cells are resolved per structure and setting by log mtime, newest wins, and only then is a tuning knob resolved to its cheapest surviving setting, so a configuration change cannot be outbid by the version it replaced. `table.md` ends with a provenance table naming the log behind every summary cell. Replaces `collect.py`, which ordered logs by filename and reported superseded numbers silently. |
| `results/results.tsv` | every measurement, one row each, tagged with its source log |
| `results/table.md` | the three tables, generated |
| `logs/*.log` | the raw runs the tables come from |
| `logs/build_*.log` | build output, for provenance |

`logs/gaps.log` has been collapsed: the GPMA and LPMA out-of-memory failures
emitted over 100,000 identical assert lines, so it keeps the run structure
plus each distinct diagnostic once with its repeat count.

## Harness source

| | |
|---|---|
| `LANCE/cpp/tests/utilities/graph_source.{h,cu}` | one edge list for every baseline; pointer-only interface |
| `LANCE/cpp/tests/utilities/graph_file_reader.hpp` | format-detecting real-world loader |
| `LANCE/cpp/tests/benchmarks/footprint_report.h` | the one output line every binary prints |
| `LANCE/cpp/tests/benchmarks/bench_args.h` | the shared command line |
| `LANCE/cpp/tests/benchmarks/<name>_footprint_bench.cu` | one binary per baseline |
| `LANCE/cpp/tests/benchmarks/{legacy_thrust,hornet_compat,faimgraph_compat,gunrock_compat}.h` | the compat headers that keep the baselines unmodified |
| `LANCE/cpp/CMakeLists.txt` | per-baseline include paths, defines, language level and RDC settings |
