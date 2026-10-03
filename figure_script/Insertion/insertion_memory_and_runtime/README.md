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

## Paper figures produced here

One subsection per figure, named by the `--figure` argument that produces it.
Only Figure 1 is implemented so far.

### Figure 1. Insertion under I1 and I2

**Measures** the device bytes a structure adds and the time it takes to absorb
a batch of new edges, with the batch arriving in ten time windows and nothing
ever removed or queried.

**Flags**

```bash
./run_insertion.sh --figure 1
```

which expands to scales 22 to 27, batches of 0.1, 1, 10, 20, 40 and 80 percent
of the base, `--stream_windows 10`, and one sweep per arrival model:

```
I1   --stream_order uniform --stream_shape monotone    --stream_hot 0 --batch_gamma 1
I2   --stream_order bursty  --stream_shape alternating --stream_hot 3 --batch_gamma 1.5
```

LANCE additionally runs behind `--inline_low_degree 1 --partition 1
--iceberg 1 --sector 1 --deep_levels 1 --rmm_pool`, which the script holds and
which is not optional.

**Plotted from** `total_B_per_edge` for footprint and `insert_ms` with
`insert_Medges_per_s` for time, off the `STREAM` rows, ten per cell.

**Relates to** *Towards Sufficient GPU-accelerated Dynamic Graph Management:
Survey and Experiment* (Lin, Zou, Su, PVLDB 18(3):599-612) in two places. The
windowed protocol is its **Figure 3(b)**, which divides the timestamp range
into `g` equal intervals and controls both `g` and the timestamp distribution
to produce hot and quiet periods. The footprint metric is its **Figure 10**,
memory inflation against a compact CSR.

**Ours** is I2's arrival order, the batch sized as a percentage of the base,
and the scale ladder. Nothing in this figure comes from the GPMA paper, since
there is no deletion in it.

---

## Reproducing it

Build the tree first. The runner does not compile anything, and never will:
it measures what is on disk, so that a sweep cannot quietly become a build.

```bash
cd dynamic_datastructure_baselines/LANCE
./build.sh libcugraph
```

Then:

```bash
cd figure_script/Insertion/insertion_memory_and_runtime
export LANCE_CONTAINER=<your container>   # optional; overrides the default
./run_insertion.sh                           # full sweep, s22..s27 x 0.1%..80%
./run_insertion.sh --figure 1                # exactly Figure 1, both arrivals
./run_insertion.sh --figure 1 --scales 22    # the preset, narrowed
./run_insertion.sh --scales "22 25"          # a subset of scales
./run_insertion.sh --pcts "1 10"             # a subset of batch sizes
./run_insertion.sh --only MOLT               # one structure instead of seven
./run_insertion.sh --only "MOLT HORNET"      # two, on a device each
./run_insertion.sh --cap 60                  # tighter per-cell wall clock
```

`--only` is the flag every runner in this tree uses; `--baselines` still works
as an alias for it.

### Which GPU runs what

With no `--only` the sweep runs four groups at once, one group per device, and
the baselines inside a group run one after another so that no two of them ever
share a device:

| device | baselines |
|---|---|
| 0 | `MOLT` `HORNET` |
| 1 | `GPMA` `LPMA` |
| 2 | `CUSTINGER` `FAIMGRAPH` |
| 3 | `GUNROCK` `GUNROCK_BIGPOOL` |

`--only` overrides the grouping and spreads instead: the first named baseline
gets device 0, the second device 1, and so on, so `--only "MOLT HORNET"` runs
both at the same time rather than serialising them on device 0. A name that is
not in the table above is refused rather than silently skipped.

Each baseline writes its own log, `logs/sweep_<tag><BASELINE>_<stamp>.log`,
ending in a `SWEEPDONE` line. There is no single combined log any more, since
concurrent baselines cannot interleave into one file and stay readable.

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

## The five batch flags in one sentence each

R-MAT scale 22 as the example. The graph starts with 64,151,890 edges. Vertex
2097152 is the biggest hub, with out-degree 50877; vertex 2425949 is an
ordinary vertex, with out-degree 4.

`--pct 10` decides how many new edges exist at all: 10% of 64,151,890, so
6,415,189 new edges get created.

`--batch_gamma G` decides who receives those new edges: at `G=1` hub 2097152
gets 3,635 of them, and at `G=2` the same hub gets 34,235 of them out of the
same 6,415,189 total, so the rest of the graph gets correspondingly fewer.

`--stream_windows 5` decides how many deliveries those edges are split into:
instead of one call with 6,415,189 edges, the structure gets 5 calls one after
another.

`--stream_hot X` decides how big each delivery is: at `X=0` the five
deliveries hold about 1.28M edges each, and at `X=2` they hold 3,760,438 then
990,767, 699,368, 552,966 and 411,650, so the first is a burst and the rest
are quiet.

`--stream_order O` decides whether one vertex's edges are spread out or arrive
together: with `uniform` hub 2097152's 3,635 edges are split roughly 727 per
delivery, and with `bursty` 1,621 of them land in a single delivery.

Every one of those 6,415,189 edges is absent from the base graph. The
candidate pool is canonicalized and differenced against the base before any
selection happens, so the count is new edges and not attempts, and
`applied_E` on the row equals `batch_E` rather than falling short of it.

The rest of this section is why each flag is defined the way it is.

## The two insertion configurations

Insertion only. Nothing here involves deletion, and neither cell is a
deletion workload wearing an insertion label.

THESE TWO ARE THE INSERTION PROTOCOL FOR THE WHOLE PAPER, AND THERE IS NO
THIRD. Every benchmark that inserts anything runs exactly these two command
lines and nothing else, on R-MAT and on the real-world datasets alike:

```
I1   --stream_order uniform --stream_hot 0 --batch_gamma 1
I2   --stream_order bursty --stream_shape alternating --stream_hot 3 --batch_gamma 1.5
```

That applies to the insertion study here, to the lookup study, to the scan
study, and to anything added later that grows a structure before measuring
it, so a lookup number and an insertion number carrying the same label were
taken over the same stream.

Two cells rather than a grid, because a reader comparing seven systems across
four studies cannot hold a four-knob sweep in their head, and a figure with
more than two stream conditions stops being readable. The knobs themselves
stay available for diagnosis, but no published row uses a setting other than
the two above.

### I1, steady and spread

```
--stream_order uniform --stream_hot 0 --batch_gamma 1
```

Equal windows, arrivals unrelated to each other, batch proportional to
existing degree. This is the protocol every number currently in `results/`
was taken with. Measured, R-MAT scale 22, 10% batch of 6,415,189 edges in 6
windows, against the 1,069,198 an even cut predicts:

```
window        w0         w1         w2         w3         w4         w5
edges    1,067,900  1,069,598  1,067,747  1,068,770  1,071,642  1,069,532
vs pred    -0.12%     +0.04%     -0.14%     -0.04%     +0.23%     +0.03%
period     quiet       hot       quiet      quiet       hot        hot
edges/src   2.704      2.712      2.705      2.708      2.711      2.709
top_src    0.0006     0.0006     0.0006     0.0006     0.0006     0.0005

batch top1_share 0.4697
```

Every window is within a quarter of a percent of an even cut. The `period`
column flickers because the label means "above the mean window", and at
`hot = 0` the windows differ only by sampling noise, so there is no busy
period to find and the labels are meaningless in this cell by design.

Per vertex, measured at 5 windows:

```
tier  example    base_deg   added   growth
high  2097152       50877    3635     7.1%
med   2425949           4       1    25.0%
low   4192422           1       0      0.0%
```

Hub 2097152's 3,635 edges are dealt out flat, its largest window holding 763
of them, 21.0%, which is 1/5 to the third digit:

```
hub 2097152, 3,635 added edges, by window
  uniform :  727   727   727   727   727      flat, peak 21.0%
```

### I2, oscillating, clustered and concentrated

```
--stream_order bursty --stream_shape alternating --stream_hot 3 --batch_gamma 1.5
```

Windows alternate hot and quiet, a vertex's edges arrive together, and the
batch leans on hubs. The weights are `1+hot` on even windows and `1` on odd,
so 4 and 1 over six windows is 15 units, predicting 1,710,717 hot and
427,679 quiet. Measured on the same graph and the same batch:

```
window        w0         w1         w2         w3         w4         w5
edges    1,690,718    442,227  1,720,636    439,154  1,740,825    381,629
vs pred    -1.17%     +3.40%     +0.58%     +2.68%     +1.76%    -10.77%
period      HOT       quiet       HOT       quiet       HOT       quiet
edges/src   8.128      5.199      8.713      5.646      9.758      6.910
top_src    0.0047     0.0151     0.0039     0.0136     0.0078     0.0069
hot:quiet ratio    3.82              3.92              4.56

batch top1_share 0.7919
```

The pattern and the labels are exact, the total is exactly 6,415,189, and the
three ratios average 4.1. THE AMPLITUDE IS NOT EXACTLY 4:1 and the reason is
worth recording: the inverse-CDF remap assumes `t` has a uniform marginal,
which holds for `uniform` but only approximately for `bursty` after the
Beta(1,2) correction and the jitter. The last quiet window, 10.8% below
prediction, is the worst cell. The hot/quiet ALTERNATION is unaffected, since
that depends on the ordering of the cut points rather than on their exact
positions.

Per vertex. The total concentration is measured; the per-tier counts are
measured only at `gamma = 1`, so that column is blank rather than guessed:

```
tier  example    base_deg   added @g=1   added @g=1.5
high  2097152       50877         3635    not measured
med   2425949           4            1    not measured
low   4192422           1            0    not measured
```

Measured at `gamma = 1`, hub 2097152's 3,635 edges split so that its largest
single window holds 1,621 of them, 44.6%, against 727 under `uniform`.
Combined with the alternating sizes above, that largest window is a hot one,
so the hub's own burst and the stream's busy period coincide:

```
hub 2097152, 3,635 added edges, by window
  uniform : 727   727   727   727   727       flat, peak 21.0%
  bursty  : 1621   ...   ...   ...   ...       peak 44.6%, rest spread
```

### Why the two do not collide

Every statistic separates, and by margins far larger than the run-to-run
noise in the first table:

| statistic | I1 | I2 |
| --- | --- | --- |
| window size spread | within 0.25% of even | 4.56x between the extremes |
| `period` sequence | flickers on noise | hot, quiet, hot, quiet, hot, quiet |
| `edges_per_src` | 2.704 to 2.712, flat | 5.199 to 9.758, rising |
| `top_src_share` | 0.0005 to 0.0006 | 0.0039 to 0.0151 |
| batch `top1_share` | 0.4697 | 0.7919 |

`edges_per_src` separates by a factor of two to four even when I2's QUIET
windows are compared against I1's larger ones, so the gap is concentration
and not window size.

### The same two cells on the real-world datasets

I1 and I2 are not R-MAT-only. The batch draw for a file is a degree-weighted
generator rather than a second generator stream, but the gamma selection and
the stream cut that follow are the same code, so both cells run unchanged on
every dataset. Measured, 10% batch, 6 windows, one run per cell per dataset:

```
dataset              batch_E      top1_share      edges_per_src        top_src_share
                                  I1  ->  I2      I1 (flat) -> I2      I1 -> I2
rmat s22           6,415,189   0.4697  0.7919   2.704-2.712 -> 5.20-9.76   0.0006 -> 0.0039-0.0151
web-Google           864,410   0.1760  0.4737   1.300-1.303 -> 1.99-2.61   0.0007 -> 0.0077-0.0413
wiki-Talk            931,913   0.5693  0.9543   1.935-1.949 -> 7.70-12.69  0.0072 -> 0.0261-0.0822
soc-twitter-2010  53,005,109   0.5711  0.8922   3.856-3.861 -> 8.93-17.25  0.0009 -> 0.0064-0.0212
roadNet-CA           553,321   0.3411  0.3755   1.026-1.028 -> 1.04-1.10   0.0000 -> 0.0000-0.0001
roadNet-TX           384,332   0.3295  0.3606   1.027-1.028 -> 1.04-1.10   0.0000 -> 0.0000-0.0002
europe_osm        10,810,932   0.0370  0.0455   1.069-1.070 -> 1.10-1.24   0.0000 -> 0.0000
```

Every dataset produced the hot, quiet, hot, quiet, hot, quiet sequence, and
every I1 window landed within half a percent of an even cut. The I2 hot to
quiet ratios against the 4.0 the weights predict:

```
rmat s22           3.82  3.92  4.56
web-Google         4.10  3.99  4.65
soc-twitter-2010   3.94  4.12  4.67
```

TWO CLASSES OF DATASET, AND THE TABLE SPLITS THEM. The four heavy-tailed
graphs separate hard: `wiki-Talk` goes from 0.57 to 0.95 top-1% share with
`edges_per_src` rising sixfold, and `soc-twitter-2010` from 0.57 to 0.89. The
three road graphs barely move, 0.34 to 0.38 on roadNet-CA and 0.037 to 0.046
on europe_osm, because `(degree + 1)^0.5` cannot do much when degree is
physically bounded by how many ways meet at an intersection. So I2 very
nearly collapses onto I1 on a road network, and a figure that shows the two
cells side by side on `europe_osm` is showing one cell twice. That is a
property of the graph and not a defect of the knob, and it is worth saying in
the paper rather than hiding: hub concentration is not a dial you can turn on
a bounded-degree topology.

`it-2004_edges_symmetric.csv` has no row yet; its run was interrupted.

### Footprint is expected to differ too, and is not measured yet

I2 touches far fewer distinct majors per window than I1: 178,400 to 208,016
in an I2 hot window against 394,966 in an I1 window on R-MAT scale 22, and
the same split shows up on every heavy-tailed dataset in the table above.
Those counts come from `graph_source` and are sound.

What does NOT follow from them is a footprint number. A resident-bytes
comparison between the two cells has to be taken under `LANCE_FLAGS`, and no
such run exists yet, so this section states the expectation and no figures.
Fewer distinct majors should mean fewer allocations, but `partition`,
`iceberg` and `rmm_pool` all change how bytes are reserved, and with
`rmm_pool` on `cudaMemGetInfo` reports the pool rather than the structure,
which is exactly the trap described under "LANCE runs behind an RMM pool"
below. Any ratio quoted before that run happens is void.

### Two remaining gaps

Stated rather than filled: the per-tier counts at `gamma = 1.5` are
unmeasured, and the windows after a hub's peak are unmeasured individually,
since the diagnostic reports only the peak and the number of windows
touched.

### Every run of these two cells goes through LANCE_FLAGS

The stream statistics above are produced by `graph_source` before a single
LANCE flag is read, so they are the same whatever the structure is built
with. Nothing else is. `partition`, `iceberg` and `rmm_pool` all default OFF
in the benchmark binary and are all ON in the sweep, so a binary invoked by
hand is not measuring the paper's configuration:

```
--inline_low_degree 1 --partition 1 --iceberg 1 --sector 1 --deep_levels 1 --rmm_pool
```

That is `LANCE_FLAGS` in `run_insertion.sh`, it is not optional, and any
timing or footprint figure taken without it is void. See "Partition and
iceberg are on" below for the measurements behind the choice.

## Which edges land together: `--stream_order`

`--stream_hot` decides HOW MANY edges a window gets. It says nothing about
WHOSE edges they are, and for every structure here that second question is
the one that sets the cost, because it decides how many distinct majors a
window touches and therefore how many buckets, blocks or segments the batch
has to open. `--stream_order` is that second knob and the two are
independent.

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
as a hot period nobody asked for. With it, `--stream_order bursty
--stream_hot 0` still gives near-equal windows, so the two knobs can be moved
one at a time.

## Which edges are in the batch at all: `--batch_gamma`

`--stream_order` changes WHEN an edge arrives. It does not change which edges
exist, so a vertex's final degree is identical under `uniform` and `bursty`.
`--batch_gamma` is the knob that changes the batch itself.

Both batch draws give a vertex new edges in proportion to the edges it
already holds. That is one specific workload, and a real burst is not spread
over the whole degree distribution: a few vertices take almost all of it. So
the composition needs a knob of its own.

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
a pool and both have a base degree.

A weight rather than a top-k cutoff, because a cutoff would make the active
set an extra parameter and would put a hard edge in the degree distribution
that nothing in a real feed has. An exponent leaves every vertex reachable and
degrades to the current draw at its own default, so one run of the sweep still
reproduces every number already measured. `G <= 1` takes the existing path
untouched.

Every run emits one `BATCH` line before anything is inserted, carrying
`gamma`, `batch_E`, and `top1_share`, the share of the batch whose major sits
in the top 1% of vertices by BASE out-degree. That set is fixed before the
batch is drawn, so the column is comparable across gammas and across
datasets, and it must rise with `G`. Measured, R-MAT scale 22, 10% batch:

| `--batch_gamma` | `top1_share` |
| --- | --- |
| 1.0 | 0.4697 |
| 1.1 | 0.5445 |
| 1.2 | 0.6161 |
| 1.3 | 0.6821 |
| 1.5 | 0.7919 |
| 2.0 | 0.9385 |
| 3.0 | 0.9946 |

Per vertex, the same change seen from the other side. The largest hub in the
graph starts at out-degree 50877 and gains 3635 edges at `G = 1`, a 7.1%
growth, against 34235 edges at `G = 2`, a 67.3% growth, out of the same total
batch of 6415189 edges. The batch size does not move with `G`; only who
receives it does.

## Every `STREAM` row says what was in its window

Neither knob is visible in a time, so neither has to be taken on trust. Each
`STREAM` line carries the contents of its own window, measured outside every
timer and identical across the seven baselines because they all read the same
stream:

| column | what it is for |
| --- | --- |
| `window_E`, `window_pct` | the window's size and its share of the batch. At `--stream_hot 0` every `window_pct` sits near `100/N`; the SPREAD of this column is the hot/quiet split |
| `period` | `hot` when the window holds more than the mean window, `quiet` otherwise. A plain threshold rather than a quantile, so it means the same thing at every `N` and can be checked by hand against `window_pct` |
| `distinct_srcs`, `edges_per_src` | distinct majors in the window, and edges per major. This is the burst evidence: a shuffle sits just above the graph's mean out-degree per window because almost every edge brings a major of its own, and `bursty` rises above it |
| `top_src_share` | the busiest major's share of the window, which catches one hub dumping its neighbourhood even when the mean barely moves |

Measured, R-MAT scale 22, 10% batch, 5 windows, `--stream_hot 0`:

| order | `edges_per_src` across the five windows | `top_src_share` |
| --- | --- | --- |
| `uniform` | 2.910, 2.917, 2.913, 2.916, 2.915 | 0.0005 to 0.0006 |
| `bursty` | 3.404, 3.505, 3.611, 3.773, 4.122 | 0.0007 to 0.0013 |

`uniform` is flat, which is what a shuffle has to be: every window is the same
random subset of the same graph. `bursty` is both higher and rising, because
the hubs have the most edges and so the windows that keep arriving late are
the ones left holding a shrinking set of busier majors.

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
LANCE_FLAGS="--inline_low_degree 1 --partition 1 --iceberg 1 --sector 1 --deep_levels 1 --rmm_pool"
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
