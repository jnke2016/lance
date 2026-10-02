# Stability of update latency

LANCE against six GPU dynamic graph systems, measured as how much the cost of
a single update varies over the lifetime of one structure rather than what it
costs on average.

**Nothing is run here.** This study has no benchmark, no runner and no
container. It is a reader over the logs
`../update/update_sliding_window/logs/` already holds, because the sliding
window emits one `UPDATE` row per slide and that row sequence IS the time
series this figure plots. Read that study's README first; everything about the
protocol, the baselines and the flags lives there and is not repeated.

---

## Paper figures produced here

### Figure 5. Stability of update latency under I1 and I2

**Measures** the spread of per-slide update cost across a long run, as the
90th percentile of every ten consecutive slides.

**Why it is a separate figure.** Figures 1 and 2 report one number per cell,
which is a mean over the windows in that cell, and a mean hides a slide that
cost twenty times its neighbours. A structure that must answer a feed in
bounded time is limited by that slide and not by the mean, so the two figures
measure different things and the worse one is the one that is missing.

**AND IT IS THE SAME MEASUREMENT AS FIGURE 2, which is the thing to be honest
about.** Same rows, same numbers, same run; the only difference is that
Figure 2 takes their mean and this one keeps them in order. So the figure
adds nothing except the variance, and it earns a place in the paper only if
the variance is there. If every curve comes out flat, including Hornet's and
cuSTINGER's, then this restates Figure 2 at the cost of a panel and should be
dropped rather than kept for completeness. That is a decision to take after
the first plot and not before it.

**What the curve should show, and why.** The survey found "obvious crests on
the latency curves of cuSTINGER, GPMA, and LPMA", and named a relocation
behind each: cuSTINGER "re-allocates double-sized memory space and moves the
original data", Hornet "has a higher chance to invoke data movement, migrating
the neighbor list to bigger memory blocks", and for the two PMAs "its
expansion becomes a bottleneck". A crest is a relocation. LANCE never
relocates a key that has already been placed and Gunrock chains a new slab
rather than moving an old one, so those two should be flat and the other five
should spike.

**Where the numbers come from.** Figure 2's logs, no new sweep:

| | |
|---|---|
| source | `../update/update_sliding_window/logs/figure2_*.log` |
| rows | one `UPDATE` line per slide |
| cells with enough slides | `--windows 5000` and `--windows 500` |

A `--windows 50` cell gives five points after binning and is not enough for a
percentile; it is in Figure 2 for the slide-size axis and is not used here.

**Plotted from** `ns_per_edge`, binned in tens, 90th percentile per bin. A
`--windows 5000` cell becomes 500 points, a `--windows 500` cell becomes 50.
The x-axis is the bin index and the y-axis is nanoseconds per edge; one line
per baseline, one panel per arrival model.

**Not `update_ms`, and this is the one trap in the figure.** I2 oscillates
hot and quiet windows at a measured ratio between 3.8 and 4.6, so a raw
millisecond curve carries a sawtooth that is the arrival stream and not the
structure, and a hot window would be indistinguishable from a rebalance.
Dividing by the window's edge count removes it. The row already carries
`ns_per_edge`, so nothing has to be recomputed, and it is also what makes the
I1 and I2 panels comparable to each other.

**Two arrival models, which is where this goes past the survey.** Theirs is a
single stream on a single dataset. I1 delivers flat windows from an unweighted
draw and is the clean case: a crest in an I1 curve can only be the structure,
because nothing in the input varies. I2 alternates hot and quiet periods and
leans the draw on hubs, which concentrates insertions on a few neighbour lists
and should make a relocating structure spill sooner and more often. The pair
is what separates "this structure relocates" from "this structure relocates
when the load is skewed".

```
I1   --stream_order uniform --stream_shape monotone    --stream_hot 0 --batch_gamma 1
I2   --stream_order bursty  --stream_shape alternating --stream_hot 3 --batch_gamma 1.5
```

**Relates to** *Towards Sufficient GPU-accelerated Dynamic Graph Management:
Survey and Experiment* (Lin, Zou, Su, PVLDB 18(3):599-612), **Figure 5** and
section 5.2.3, for both the metric and the binning: "desired DGM systems
should strive to minimize substantial variations in latency across various
batches, especially as long-term data management services... We report the 90
percentile latency of every 10 consecutive batches." The long run it is
computed over is the sliding window of *Accelerating Dynamic Graph Analytics
on GPUs* (Sha, Li, He, Tan, PVLDB 11(1):107-120), which is what holds the live
edge count fixed so that a crest cannot be a graph that simply grew.

**Ours** is the pair of arrival models, the per-edge normalisation that makes
them comparable, and the R-MAT scale ladder in place of their single dataset.

---

## Before it can be plotted

Figure 2 has to have run. Nothing in this directory can produce a point on its
own, and a cell that Figure 2 did not run, or that hit its wall clock before
finishing its slides, leaves a short series rather than a missing one — so the
reader has to check `n_windows` against the number of `UPDATE` rows it
actually found and refuse the cell rather than plot a truncated curve.

`../update/update_sliding_window/collect.py` is not the reader for this. It
collapses the per-slide rows into one row per cell, which is exactly the
aggregation this figure exists to undo.
