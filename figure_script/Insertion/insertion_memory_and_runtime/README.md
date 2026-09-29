# Insertion cost and footprint growth

LANCE against six GPU dynamic graph systems, measured as the device bytes a
structure adds and the time it takes when a batch of new edges is inserted
into a graph that has already been built.

This is the companion to `../../memory_footprint/memory_foot_print_graph_creation`,
which measures the same structures after construction and before any
mutation. The environment, the edge list, the container and the flags are
identical; only the thing being timed differs. Read that README first for
anything this one does not repeat.

The six baselines are the ones evaluated in *Towards Sufficient
GPU-accelerated Dynamic Graph Management: Survey and Experiment* (Lin, Zou,
Su, PVLDB 18(3):599-612): cuSTINGER, Hornet, faimGraph, Gunrock, GPMA and
LPMA.

---

## Reproducing it

```bash
cd figure_script/Insertion/insertion_memory_and_runtime
./run_insertion.sh                        # full sweep, s22..s27 x 0.1%..80%
./run_insertion.sh --scales "22 25"       # a subset of scales
./run_insertion.sh --pcts "1 10"          # a subset of batch sizes
./run_insertion.sh --device 0             # which GPU the sweep owns
./run_insertion.sh --baselines "MOLT"     # one structure instead of seven
./run_insertion.sh --cap 60               # tighter per-cell wall clock
```

The whole batch arrives in one call unless `--stream_windows` is given, which
cuts it into that many groups delivered one after another, each into a
structure the earlier groups have already grown. `--stream_hot` shapes the
timestamps that decide the split: at 0 they are uniform and the groups come
out near-equal in size, and above 0 the mass shifts towards the early groups,
giving busy and quiet periods. The figures in `figures/dynamic_batch_insertion`
are produced by:

```bash
./run_insertion.sh --scales 25 --stream_windows 10 --stream_hot 0
```

A full sweep runs for hours. Start it detached and it survives a lost
connection:

```bash
setsid nohup ./run_insertion.sh --device 0 > /path/to/sweep.out 2>&1 </dev/null & disown
```

The script runs every cell, writes `logs/sweep_<timestamp>.log`, and then
calls `collect.py` to regenerate `results/`. Nothing there is written by hand.
Re-running a cell supersedes it rather than duplicating it: `collect.py` keys
on (baseline, scale, percentage) and a later log wins, ordered by mtime.

`collect.py` can be re-run on its own at any time, since it only parses
`logs/`. It writes `results.tsv` and `stream_results.tsv`, which keep every
row from every log including superseded ones, and `resolved.tsv` and
`stream_resolved.tsv`, which hold the one row per cell the tables report. The
plotting scripts read only the resolved pair, so a figure cannot disagree with
a table:

```bash
python3 collect.py .
python3 figures/static_batch_insertion/plot_static_batch.py
python3 figures/dynamic_batch_insertion/plot_dynamic_batch.py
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
# build
docker exec -e CUDA_VISIBLE_DEVICES=6 "$LANCE_CONTAINER" bash -lc '
  source /opt/conda/etc/profile.d/conda.sh && conda activate ppopp-dynamic-graph
  cd <repo>/dynamic_datastructure_baselines/LANCE/cpp/build
  cmake .. -GNinja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=ON
  ninja -j32 MOLT_INSERTION_BENCH HORNET_INSERTION_BENCH CUSTINGER_INSERTION_BENCH \
             FAIMGRAPH_INSERTION_BENCH GUNROCK_INSERTION_BENCH \
             GPMA_INSERTION_BENCH LPMA_INSERTION_BENCH'

# one case
docker exec -e CUDA_VISIBLE_DEVICES=6 "$LANCE_CONTAINER" bash -lc '
  source /opt/conda/etc/profile.d/conda.sh && conda activate ppopp-dynamic-graph
  cd <repo>/dynamic_datastructure_baselines/LANCE/cpp/build
  export LD_PRELOAD=$PWD/libcugraph.so
  ./MOLT_INSERTION_BENCH --rmat_scale 24 --rmat_edge_factor 16 --pct 10 \
     --inline_low_degree 1 --partition 0 --iceberg 0 --sector 1'
```

**`LD_PRELOAD` is not optional.** The conda environment carries an unrelated
`libcugraph.so` with the same soname. Without the preload the benchmarks bind
to that one and either fail to resolve LANCE's symbols or silently measure
the wrong library.

### Benchmark command line

Every binary accepts the same flags (`LANCE/cpp/tests/benchmarks/bench_args.h`):

```
--rmat_scale N         R-MAT with 2^N vertices        (default 22)
--rmat_edge_factor N   edges per vertex               (default 16)
--pct P                batch size as a percentage of the base edge count
--file PATH            a real-world graph instead
--device N             CUDA device ordinal            (default 0)
--symmetrize           add the reverse of every edge before deduplicating
--rmm_pool             LANCE only: run behind an RMM pool, see below
--inline_low_degree B  LANCE only, see below          (default 1)
--partition B          LANCE only                     (default 0)
--iceberg B            LANCE only                     (default 0)
--sector B             LANCE only                     (default 1)
```

### LANCE flags, and why they are stated rather than defaulted

The runner passes them explicitly:

```
LANCE_FLAGS="--inline_low_degree 1 --partition 1 --iceberg 1 --sector 1 --rmm_pool"
```

This is the configuration `base_fixture.hpp` uses for every other LANCE
measurement in the project, so it is what the rest of the paper's numbers
were taken with. `create_molt_graph_from_edgelist` defaults all four to
false, so calling it in short form silently measures a different structure:
scale 22 came out at 432 MiB with the flags off against 406 MiB with them on.
Both the flag set and the configuration actually used are written into the
`note=` field of every output line, so a table can never drift from the
structure that produced it.

The insertion call itself uses `molt_insert_edges(..., do_expensive_check =
false, unique_pairs = false, skip_present = false)`, matching the established
LANCE-against-Hornet insertion benchmark. See the duplicate section below for
why `skip_present` in particular is off.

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

### LANCE runs behind an RMM pool

`--rmm_pool` is always on for LANCE, and it changes the timing rather than
the memory.

Without it, LANCE calls `cudaMalloc` inside the timed region and the timer
measures the driver as much as the insertion. Measured at scale 23 with an
80% batch: 95.0 ms unpooled against 36.1 ms pooled, so roughly 60% of the
unpooled figure was allocator cost. It also accounted for most of the
run-to-run variance; at scale 25 and above the large batches went from 40 to
116% relative standard deviation down to 0 to 4%.

The memory columns are untouched because the benchmark switches their source
along with the allocator:

```cpp
auto const mark = [&]() -> int64_t {
  return args.rmm_pool
           ? static_cast<int64_t>(stats_mr->get_bytes_counter().value)
           : insertion::device_used_bytes();
};
```

With the pool on, the marks come from an RMM `statistics_resource_adaptor`,
which reports what the structure asked for and never the pool behind it. The
same cell gives 552.002 MiB pooled against 554.000 MiB unpooled, the
difference being allocation granularity rather than the 1,024 MiB the pool
would otherwise have added.

The pool is a `pool_memory_resource` with a 1 GiB initial size and no
maximum, so it grows rather than falling back to the driver mid-insertion.

**This is not the same as Gunrock's slab pool or faimGraph's arena, and is
not accounted for the same way.** Those are allocated, owned and freed by the
structure itself, `SlabHashGraphBase` doing `new DynamicAllocatorT` in its
constructor and `delete` in its destructor, so no other allocation can use
them and they are counted against those systems. An RMM pool is process-wide
infrastructure that LANCE borrows from and returns to, so charging LANCE for
it would be wrong.

### Gunrock environment variables

Gunrock alone reads `GUNROCK_LOAD_FACTOR` (default 0.70). The runner drops it
to 0.50 at scale 26 and above, where its per-vertex tables otherwise exhaust
the slab pool they share.

---

## What is being measured

### The protocol

Build the full base graph. Then insert **one batch of edges the structure
does not already hold**, sized at a fraction of the base edge count. Build
and insertion are timed and measured separately.

The batch is new edges rather than a re-insertion of existing ones, because
re-inserting edges the structure already holds measures duplicate handling,
which the seven systems do completely differently, instead of measuring
insertion. `graph_source::insert_batch` draws a seed-1 R-MAT list,
canonicalises it the same way as the base, and takes its set difference
against the base, so nothing in the batch is already present.

Every baseline receives **the same base graph and the same batch**, handed
out as plain pointers by `LANCE/cpp/tests/utilities/graph_source.{h,cu}`.

### The output line

One line per run, defined by `LANCE/cpp/tests/benchmarks/insert_report.h`:

```
INSERT baseline=... pct=... base_E=... batch_E=... applied_E=...
       build_ms=... insert_ms=... base_MiB=... total_MiB=... delta_MiB=...
       total_B_per_edge=... insert_Medges_per_s=... note="..."
```

| field | meaning |
|---|---|
| `base_MiB` | device bytes resident after the base graph is built, by `cudaMemGetInfo` |
| `total_MiB` | device bytes resident after the batch has been inserted |
| `delta_MiB` | the difference, which is what the insertion cost in memory |
| `insert_ms` | wall clock of the insertion call alone, not the build |
| `applied_E` | edges the structure reports it actually stored, where it reports one |

`delta_MiB` is zero for a structure that preallocated enough room during
construction. That is a real result, not a missing measurement: faimGraph and
Gunrock both absorb every batch size at every scale without asking the driver
for another byte, having already paid for the room up front.

---

## Duplicate handling is not uniform, and cannot be made so

The systems disagree on whether an insertion probes for the key before
writing it. That probe is pure overhead here, since the batch is differenced
against the base and can contain nothing already present, so it was switched
off wherever a switch exists.

| baseline | probes? | mechanism |
|---|---|---|
| LANCE | no | `skip_present` flag, off |
| Hornet | no | `removeBatchDuplicates` and `removeGraphDuplicates`, both off |
| faimGraph | **yes, unavoidably** | `d_edgeInsertionVertexCentricSorted` compares each update against the adjacency as it merges and skips matches, marked `// Duplicate to graph, skip these` in its own source. This is separate from `edgeUpdateDuplicateChecking`, which is an extra pass that is not called |
| Gunrock | no, after a change | see below |
| cuStinger | **yes, unavoidably** | `deviceUpdatesSweep1` scans the destination's adjacency per edge, then `deviceRemoveInsertedDuplicates` cleans up |
| GPMA | **yes, inherently** | `locate_leaf_kernel` binary-searches the sorted array per key and `handle_del_mod` overwrites on a hit |
| LPMA | **yes, inherently** | the same locate-then-merge path as GPMA |

Gunrock was the one case that could be equalised. `kernels/map/insert.cuh`
called SlabHash's `insertPairUnique`, which walks the destination's slab list
comparing keys before it writes; it now calls `insertPair`, which ballots
only on an empty slot. The two have identical parameter lists. This is
annotated in place, see the provenance section.

cuStinger cannot be equalised cheaply: its probe finds the free slot and the
duplicate in the same scan, so the scan *is* the allocation bookkeeping.
GPMA and LPMA cannot be equalised at all, because the binary search is how a
PMA insertion finds its position, and neither can faimGraph, whose merge
compares against the adjacency by construction. **The insertion times of
those four therefore include work LANCE, Hornet and Gunrock do not do, and
should be read as an upper bound.**

The batch cannot contain a duplicate in any case, since `graph_source`
deduplicates it and differences it against the base, so every one of these
probes is pure overhead here rather than useful work.

---

## Repeats, and why the minimum is reported

Every cell is run several times and `collect.py` reports the **minimum**
insertion time of the group, with the relative standard deviation printed
beside it per scale so the spread is visible rather than hidden. Memory is
deterministic and is not repeated.

A repeat is a fresh process, not a loop inside one: insertion mutates the
structure, so a second insertion into an already-grown structure is not the
same measurement as the first.

| baseline | repeats | why |
|---|---|---|
| all others | 5 | fast enough that a fixed perturbation dominates one measurement |
| cuStinger | 2 | 10% median relative standard deviation; its insertions run for seconds |
| faimGraph | 1 | 1% median, at most 2% on all but one cell |

The minimum rather than the mean, and the reason is measured rather than
conventional. The variance does not track which system is running, it tracks
how much the system leans on the driver during insertion: Gunrock and
faimGraph, which allocate from pools reserved at construction, sit at 0 to
3%, while Hornet at 58% median and LANCE at 32% both call `cudaMalloc` as the
batch arrives. Giving LANCE a pool collapsed its spread to 0 to 4% at the
large cells, which confirms the source. Against that kind of contamination
the fastest run is the closest to an uncontaminated one, and the rule is
applied identically to all seven.

A cell whose most recent attempt failed is reported as a failure, not as
whatever an older log happens to hold for it. This matters: fifteen faimGraph
cells timed out after its insertion was repaired, and without that rule they
kept showing numbers from the run where the insertion stored nothing.

---

## Every `n/a`, and which of five reasons it is

An `n/a` in `results/table.md` is not one claim. These are five different
statements, they will be re-run on different terms, and reading them as one
gets the conclusions wrong. The one-shot protocol as of 2026-09-28:

| reason | cells | is it a limit of the baseline? |
|---|---|---|
| never attempted | cuStinger, GPMA, LPMA at s26 and s27; Gunrock at s27 | unknown. Not run, so it is not in the failure table either |
| skipped, measured to fail once | Gunrock, 11 cells; Hornet s26 80%, s27 40%, s27 80% | yes for Gunrock, yes for Hornet one-shot but NOT under streaming |
| exceeded the cap | faimGraph s26 20%, 40% and s27 10%, 20%, 40%; `GUNROCK_BIGPOOL` s24 80%, s25 40%, 80%, s26 40%, 80% | yes, and not marginally |
| `SIGABRT`, out of memory | GPMA s25 80%; LANCE s27 80% | for GPMA yes, for LANCE no. See below |
| `error exit`, illegal memory access | faimGraph at 80%, every scale from s22 to s27 | unresolved |

**Never attempted** is `baselines_for_scale`, the next section. The cells were
never run, so they appear in neither the tables nor the failure list, and
anyone re-running them starts from nothing.

**Skipped** is `skip_cell`, the section after that. It is a cached measurement
and not a rule: each entry failed once on the one-shot protocol and is skipped
thereafter, which is why the log records `rc=skipped` rather than an exit code.
Hornet's three entries are the ones to watch, because `skip_cell` returns
early under `--stream_windows` and those cells do complete when the batch
arrives in windows.

**The cap** is not a near miss for faimGraph. Its s26 10% cell took 290 s
against a 120 s cap, so every larger cell is hopeless rather than borderline,
and raising the cap is not the fix. `GUNROCK_BIGPOOL` hitting the cap is the
2 GiB-pool build spinning in `warp_allocate`, which has no exhaustion exit
and so never fails; it stops making progress instead.

**`SIGABRT` needs separating by cause.** GPMA at s25 80% is the structure
exhausting the device. LANCE at s27 80% is not: RMM failed on a single
12.59 GiB request from the batch generator, which is the harness running out
of room to hold a 1.69 billion edge batch beside a 2.11 billion edge base on
a 97 GB card. Nothing about LANCE was measured there. The fix is in
`graph_source.cu`, generating the batch in pieces, not in LANCE.

**faimGraph's 80% crash is still open.** The fault is reported from
`MemoryManager.cuh:112`, which is the `cudaMemcpy` in
`updateMemoryManagerHost` copying the device-side manager back to the host.
That call only surfaces a fault an earlier kernel raised, so the line names
the synchronisation point rather than the bug, and whether the cause is arena
exhaustion has not been established. It reproduces at 80% at every one of the
six scales, which is the clue worth following: a fault that is scale
independent is unlikely to be the arena running out.

---

## Which cells are skipped, and why

Two levels of exclusion, both in `run_insertion.sh`.

### By scale, in `baselines_for_scale`

A system that cannot build a graph cannot be asked to insert into one, so the
per-scale list is exactly the set that completed in the memory-footprint
experiment.

| scale | baselines run | who is excluded and why |
|---|---|---|
| 22, 23, 24, 25 | all seven | none |
| 26 | LANCE, Hornet, faimGraph, Gunrock | cuStinger aborts, GPMA and LPMA exhaust device memory at build |
| 27 | LANCE, Hornet, faimGraph | the above, plus Gunrock, which runs out of memory building |

### By individual cell, in `skip_cell`

Building a graph at a scale does not imply absorbing every batch size at that
scale. These cells were measured to fail and the failure is a property of the
baseline, not of the harness.

| baseline | cells skipped | why |
|---|---|---|
| Gunrock | s23 80%; s24 40%, 80%; s25 and s26 at 10% and above | slab pool exhausted, and the allocator hangs rather than failing |
| Hornet | s26 80%, s27 40%, s27 80% | genuine device exhaustion, confirmed after its 32-bit byte count was widened: `out of memory cudaMalloc` inside `SoAData.i.cuh` for the first two, thrust `bad_alloc` for the last. Hornet adds 36,636 MiB to absorb a 40% batch at s26, so twice that does not fit beside the graph on a 97 GB card. |

cuStinger's six failures and Hornet's at s25 80% were 32-bit overflows inside
those baselines rather than limits. They are patched, all seven cells now
produce numbers, and they are deliberately absent from the list above.

**The Gunrock limitation, stated fully.** Its overflow slabs come from one
eager `cudaMalloc` whose size is fixed at compile time:
`log_num_mem_blocks = 8` and `num_super_blocks = 32` in SlabHash's
`slab_hash_global.cuh` give 256 memory blocks of 32 KiB per super block, so
32 MiB each and 1.00 GiB in total, about 8.4M slabs or 126M overflow edges.
There is no resize or rehash path anywhere in the library. When the pool is
full the allocator does not report it: `warp_allocate` in `slab_alloc.cuh`
runs

```cpp
if (free_lane == 0) { updateMemBlockIndex(...); read_bitmap = ...; continue; }
```

inside a `while` with no exhaustion exit, so it re-picks a block forever and
the kernel spins until the cap. `num_super_blocks` cannot be raised, since
the slab address gives the super block index only five bits, bits 27 to 31.
`log_num_mem_blocks` can be raised as far as 16, bits 10 to 26 being
available, and that does make these cells run. It is not done in the main
configuration, because the pool is allocated eagerly so the whole increase
lands in Gunrock's build footprint.

Instead there is a second binary, `GUNROCK_BIGPOOL_INSERTION_BENCH`, built
from the same source with `SLABHASH_LOG_NUM_MEM_BLOCKS=9`, a 2 GiB pool.
`slab_hash_global.cuh` takes that macro and defaults to 8, so an ordinary
build is byte-for-byte the shipped configuration. The value is a CMake cache
variable, `-DIPDPS_GUNROCK_LOG_MEM_BLOCKS=N`, so the smallest pool that
clears a given cell can be found rather than assumed.

Measured with the 2 GiB pool: s23 80% completes in 12.4 ms and s24 40% in
12.4 ms, both of which hang at 1 GiB, and s26 10% completes in 11.4 ms.
s24 80% still hangs, so it needs more. The cost is visible in the same lines:
at s23 the build goes from 4,006 MiB to 5,030 MiB, exactly the 1,024 MiB of
extra pool, and bytes per edge from 23.20 to 22.66.

**The big-pool binary is not yet wired into `run_insertion.sh`.** The eleven
cells remain skipped.

### faimGraph runs on VERTEXCENTRICSORTED, not the shipped STANDARD

faimGraph's `configuration.xml` asks for `<updatevariant>standard</updatevariant>`,
which runs one thread per update and takes a per-vertex spinlock for each.
Under R-MAT every edge aimed at the same vertex serialises on that lock.
Instrumented at scale 22 with a 1% batch: **17,926,665,322 failed lock
acquisitions for 641,518 updates**, against 230,287,140 useful slot
comparisons, so 78 spins for every unit of real work. Contention grows with
the square of the batch, and a 10% batch did not finish in 300 s.

The vertex-centric kernels are indexed by vertex, so one thread owns a vertex
and all of its updates and no lock is needed: neither
`d_edgeInsertionVertexCentric` nor `d_edgeInsertionVertexCentricSorted`
mentions `locking`, `atomicExch` or `atomicCAS`. `SORTED` is chosen over
plain `VERTEXCENTRIC` because the latter additionally calls
`edgeUpdateDuplicateChecking`, a presence-probe pass the other systems do not
pay. faimGraph sorts the batch itself inside that path, so it is handed the
same unsorted batch as everyone else.

This is a configuration choice, not a change to faimGraph: all four variants
are paths it ships and dispatches on.

### The per-cell cap

`CAP=120` seconds, a cap and not a measurement, applied **per run** rather
than per cell: each repeat gets its own budget, and a cell that fails breaks
out of the repeat loop immediately so a failure costs one cap and not five.

It exists because Gunrock spins rather than failing, and because faimGraph's
cost grows steeply with batch size. faimGraph gets its own larger cap,
`CAP_FAIMGRAPH=600`, and is the only baseline that needs one: it was the sole
source of timeouts in the sweep of 2026-09-26, where every other system's
slowest single run sat well inside 120 s (cuStinger 43.8 s, Hornet 5.9 s,
LPMA 4.3 s, LANCE 1.9 s, GPMA 0.9 s).

---

## Baseline provenance and what was changed

The four systems left byte-for-byte upstream by the footprint experiment
needed three further changes to survive insertion at scale. **Every edit is
annotated in place** with a `NOTE: MODIFIED FROM THE ORIGINAL` header giving
the reason, with the original code preserved verbatim in a comment.

| baseline | file | change |
|---|---|---|
| cuStinger | `src/update.cpp` | `BatchUpdateData`'s offset accumulator `pos` was `length_t`, an `int32_t`, advancing 24 bytes per batch edge and wrapping past about 89M edges. Widened to `int64_t`. Bracketed by measurement: batches of 51M and 52M succeeded, 103M and 104M crashed, which is exactly 2^31 / 24. |
| cuStinger | `include/cuStingerDefs.hpp`, `src/alloc.cu` | `allocHostArray` and `allocDeviceArray` took their element count as `length_t`, so `BatchUpdateData`'s `int64_t` arena size was truncated to a negative `int32` before the allocation was attempted. Widened to `int64_t`, and the `eleSize*elements` product promoted, since that multiplication wrapped on its own. |
| cuStinger | `include/cuStingerDefs.hpp`, `src/alloc.cu` | the four `copyArray*` wrappers had the identical defect, and this was the one that actually crashed: `memcpy` received the truncated negative count as an enormous `size_t`. A `gdb` backtrace put the fault in libc under `BatchUpdate::BatchUpdate`, which is what identified it. Widened and promoted the same way. |
| Hornet | `hornet/include/Core/SoA/impl/SoAData.i.cuh` | `allocate` took its byte count as `int`, and callers computed `SizeSum<Ts...>::value * _capacity` in 32-bit. At 8 bytes per slot that overflows past about 268M slots; the negative result failed the `num_bytes > 0` guard so no allocation happened, and the following copy reported the misleading `invalid argument cudaMemcpy(ToDevice)`. Both overloads widened to `int64_t` and all three products promoted at the call site, since widening the parameter alone leaves the product already wrapped. Bracketed by measurement: 209M edges worked, 419M failed, which is exactly 2^31 / 8. Construction never hit this because it builds block arrays of 2^23 slots rather than one buffer sized to the batch. |
| Gunrock | `gunrock/graph/dynamic_graph/kernels/map/insert.cuh` | `insertPairUnique` replaced by `insertPair`, to remove the presence probe the other systems do not pay. See the duplicate section. |

The GPMA and LPMA dynamic-parallelism port, and everything else about the
baselines, is described in the footprint experiment's README and is unchanged
here.

---

## Files here

| | |
|---|---|
| `run_insertion.sh` | the script that produced everything in `results/` |
| `collect.py` | parses the `INSERT` and `STREAM` lines out of `logs/` into `results/`. Logs are ordered by mtime, since "a later log wins" is a statement about time and the footprint experiment had exactly this bug with a log whose name sorted after a timestamped one. Exit codes are kept per mode, so a one-shot timeout cannot delete a streaming measurement of the same cell |
| `results/results.tsv` | every one-shot measurement, one row each, tagged with its source log |
| `results/stream_results.tsv` | every streaming window, one row each, tagged with its source log |
| `results/table.md` | the generated tables: five per scale one-shot, eight per scale streaming, plus the failures for each |
| `logs/*.log` | the raw runs the tables come from, three of them |
| `logs/superseded/` | earlier sweeps that no longer back any cell, kept as the record of how the current numbers were reached; `collect.py` does not recurse |
| `logs/cross_check_gpu0/` | LANCE and Hornet re-measured on device 0 to test whether device 6 was penalising them. It was not: median ratio 1.03 across 69 shared cells |
| `figures/` | the plotting script and its output |

## Harness source

| | |
|---|---|
| `LANCE/cpp/tests/utilities/graph_source.{h,cu}` | one base graph and one batch for every baseline; pointer-only interface |
| `LANCE/cpp/tests/benchmarks/insert_report.h` | the one output line every binary prints |
| `LANCE/cpp/tests/benchmarks/bench_args.h` | the shared command line |
| `LANCE/cpp/tests/benchmarks/<name>_insert_bench.cu` | one binary per baseline |
| `LANCE/cpp/CMakeLists.txt` | `ConfigureBaselineExperiment`, which builds both the footprint and the insertion binary for each baseline |
