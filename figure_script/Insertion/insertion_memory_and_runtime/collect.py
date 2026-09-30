#!/usr/bin/env python3
"""Turn the INSERT lines in logs/ into results/results.tsv and table.md.

Every insertion benchmark prints one line in the format defined by
LANCE/cpp/tests/benchmarks/insert_report.h, so collecting a sweep is parsing,
never transcription. Run with the directory holding logs/ as the only
argument.
"""

import glob
import os
import re
import sys

FIELDS = [
    "baseline", "graph", "pct", "V", "base_E", "batch_E", "applied_E",
    "build_ms", "insert_ms", "base_MiB", "total_MiB", "delta_MiB",
    "total_B_per_edge", "insert_Medges_per_s", "note",
]

# NOTE 2026-09-28: the STREAM lines are collected here too. They were being
# written to logs/ and read by nobody, so the dynamic-batching comparison had
# to be recomputed by hand every time it was asked for. Same file, same
# rules; see stream_cells below for the one rule that differs.
STREAM_FIELDS = [
    "baseline", "graph", "pct", "w", "n_windows", "hot", "V", "base_E",
    "window_E", "cum_E", "applied_E", "insert_ms", "base_MiB", "total_MiB",
    "delta_MiB", "total_B_per_edge", "insert_Medges_per_s", "note",
]

# LANCE first; the rest ordered as in the footprint experiment.
ORDER = ["MOLT", "Hornet", "cuStinger", "faimGraph", "Gunrock", "GPMA", "LPMA"]
LABEL = {"MOLT": "LANCE"}


# THE TABLE AXIS IS THE GRAPH, NOT THE R-MAT SCALE. It used to be the scale
# alone, parsed with `rmat s(\d+)` and skipping the row when that did not
# match, so every real-world measurement in logs/ was silently dropped and no
# dataset could ever reach a table.
#
# Both spellings have to normalise to the same axis, because the INSERT line
# and the "----- B <graph> pct=P" marker that carries the exit code are parsed
# separately: a line says "rmat s24 ef16" or "roadNet-CA.mtx [MatrixMarket]",
# while a marker says "s24" or "roadNet-CA.mtx". Reducing both to "s24" /
# "roadNet-CA.mtx" is what keeps a cell's measurement and its outcome on the
# same key.
def axis_of(graph):
    m = re.search(r"rmat s(\d+)", graph)
    return "s" + m.group(1) if m else graph.split(" [")[0]


# R-MAT in scale order first, then the datasets alphabetically.
def axis_order(a):
    m = re.fullmatch(r"s(\d+)", a)
    return (0, int(m.group(1)), "") if m else (1, 0, a)


def axis_title(a):
    m = re.fullmatch(r"s(\d+)", a)
    return f"Scale {m.group(1)}" if m else a

# The cause is not inferred from the code. 134 and 139 were both traced to
# 32-bit overflows inside the baselines, not to exhaustion, so the label
# reports the signal and leaves the diagnosis to the log and the README.
EXIT = {
    "1": "error exit", "124": "exceeded the cap",
    "134": "SIGABRT", "139": "SIGSEGV",
}

# The runner spells baselines in upper case; the report spells them the way
# each project does.
RUNNER = {"MOLT": "LANCE", "HORNET": "Hornet", "CUSTINGER": "cuStinger",
          "FAIMGRAPH": "faimGraph", "GUNROCK": "Gunrock"}

# The runner token spelled the way the benchmark's own output line spells it,
# which is how a cell's outcome is matched to its measurement.
EMIT = {"MOLT": "MOLT", "HORNET": "Hornet", "CUSTINGER": "cuStinger",
        "FAIMGRAPH": "faimGraph", "GUNROCK": "Gunrock", "GPMA": "GPMA",
        "LPMA": "LPMA"}


def main(root):
    # NOTE 2026-09-28: mtime, not the filename. Every log here happens to be
    # sweep_<timestamp>.log so the two orders agree today, but "a later log
    # wins" is a statement about time and nothing stops a log from being
    # named otherwise. The footprint experiment had exactly this bug and
    # reported three-day-old numbers because sweep_all.log sorts after
    # sweep_20260928_115731.log.
    paths = sorted(glob.glob(os.path.join(root, "logs", "*.log")),
                   key=lambda p: (os.path.getmtime(p), os.path.basename(p)))

    rows, stream_rows = [], []
    for path in paths:
        src = os.path.basename(path)
        for line in open(path, errors="replace"):
            if line.startswith("INSERT"):
                g = dict(re.findall(r'(\w+)=("[^"]*"|\S+)', line))
                rows.append((src, {k: g.get(k, "").strip('"') for k in FIELDS}))
            elif line.startswith("STREAM"):
                g = dict(re.findall(r'(\w+)=("[^"]*"|\S+)', line))
                stream_rows.append(
                    (src, {k: g.get(k, "").strip('"') for k in STREAM_FIELDS}))

    out = os.path.join(root, "results")
    os.makedirs(out, exist_ok=True)

    with open(os.path.join(out, "results.tsv"), "w") as f:
        f.write("\t".join(["source_log"] + FIELDS) + "\n")
        for src, g in rows:
            f.write("\t".join([src] + [g[k] for k in FIELDS]) + "\n")

    with open(os.path.join(out, "stream_results.tsv"), "w") as f:
        f.write("\t".join(["source_log"] + STREAM_FIELDS) + "\n")
        for src, g in stream_rows:
            f.write("\t".join([src] + [g[k] for k in STREAM_FIELDS]) + "\n")

    # (baseline, scale, pct) -> row, one row per cell.
    #
    # Two rules, and they compose. Within one log a cell appears once per
    # repeat, and the fastest insertion of the group is kept: the run script
    # repeats every cell because single measurements at these sizes vary by
    # up to 3.7x. Across logs a later log wins outright, so re-running a cell
    # supersedes its earlier measurements rather than competing with them.
    cells, scales, pcts = {}, set(), set()
    groups = {}
    for src, g in rows:
        s, p = axis_of(g["graph"]), float(g["pct"])
        scales.add(s)
        pcts.add(p)
        key = (g["baseline"], s, p)
        # A later log replaces an earlier one outright rather than pooling
        # with it, so re-running a cell supersedes its old measurements.
        if key not in groups or groups[key][0] != src:
            groups[key] = (src, [])
        groups[key][1].append(g)

    for key, (src, reps) in groups.items():
        times = [float(r["insert_ms"]) for r in reps]
        best = min(times)
        mean = sum(times) / len(times)
        var = sum((t - mean) ** 2 for t in times) / len(times)
        g = dict(reps[0])          # memory is deterministic across repeats
        # The minimum, not the mean: the run-to-run variance is a fixed
        # additive perturbation that lands on short measurements, so the
        # fastest run is the closest to an uncontaminated one. The spread is
        # reported beside it rather than hidden.
        g["insert_ms"] = "%.6f" % best
        g["insert_n"] = str(len(times))
        g["insert_rsd_pct"] = "%.6f" % (100.0 * (var ** 0.5) / mean if mean > 0 else 0.0)
        # Throughput follows the reported time rather than carrying over.
        batch = float(g["batch_E"]) if g["batch_E"] else 0.0
        g["insert_Medges_per_s"] = "%.6f" % (
            batch / (best / 1000.0) / 1e6 if best > 0 and batch else 0.0)
        # Per-edge cost, so cells that insert different numbers of edges are
        # comparable. A figure that scatters raw milliseconds across cells is
        # plotting batch size.
        g["insert_ns_per_edge"] = "%.6f" % (
            best * 1e6 / batch if batch else 0.0)
        g["source_log"] = src
        cells[key] = g
    # --- the streaming protocol -------------------------------------------
    #
    # A cell here is not one measurement but a sequence: the batch arrives in
    # n_windows pieces and each piece is timed separately, so what a repeat
    # produces is a curve and not a number. Grouping therefore differs from
    # the one-shot path in one way and only one: a repeat is a consecutive
    # run of n_windows lines, and the repeat kept is the one with the
    # smallest total, for the same reason the one-shot path keeps the
    # fastest single run.
    #
    # The window curve is the reason this protocol exists, so the summary
    # keeps its ends: w_first is the cost of inserting into the base graph,
    # w_last the cost of inserting into a graph that has already absorbed
    # nine windows, and degrade is their ratio. A structure whose cost per
    # edge does not depend on how much it already holds has degrade near 1.
    stream_cells, s_scales, s_pcts = {}, set(), set()
    s_groups = {}
    for src, g in stream_rows:
        if not g["n_windows"]:
            continue
        s, p = axis_of(g["graph"]), float(g["pct"])
        s_scales.add(s)
        s_pcts.add(p)
        key = (g["baseline"], s, p)
        if key not in s_groups or s_groups[key][0] != src:
            s_groups[key] = (src, [])
        s_groups[key][1].append(g)

    for key, (src, wins) in s_groups.items():
        n = int(wins[0]["n_windows"])
        if n <= 0:
            continue
        reps = [wins[i:i + n] for i in range(0, len(wins), n)]
        # A truncated repeat is a killed run, not a fast one.
        reps = [r for r in reps if len(r) == n]
        if not reps:
            continue
        total = lambda r: sum(float(x["insert_ms"]) for x in r)
        best  = min(reps, key=total)
        t     = total(best)
        first, last = float(best[0]["insert_ms"]), float(best[-1]["insert_ms"])
        cum   = float(best[-1]["cum_E"])
        g = dict(best[-1])
        g["total_ms"]   = "%.6f" % t
        g["w_first_ms"] = "%.6f" % first
        g["w_last_ms"]  = "%.6f" % last
        g["degrade"]    = "%.6f" % (last / first if first > 0 else 0.0)
        g["stream_Medges_per_s"] = "%.6f" % (cum / (t / 1000.0) / 1e6 if t > 0 else 0.0)
        g["added_MiB"]  = "%.6f" % (float(g["total_MiB"]) - float(g["base_MiB"]))
        g["n_repeats"]  = str(len(reps))
        g["insert_ns_per_edge"] = "%.6f" % (t * 1e6 / cum if cum else 0.0)
        g["source_log"] = src
        stream_cells[key] = g

    scales, pcts = sorted(scales, key=axis_order), sorted(pcts)
    s_scales, s_pcts = sorted(s_scales, key=axis_order), sorted(s_pcts)
    names = [n for n in ORDER if any((n, s, p) in cells
                                     for s in scales for p in pcts)]
    s_names = [n for n in ORDER if any((n, s, p) in stream_cells
                                       for s in s_scales for p in s_pcts)]

    def render(rows_):
        w = [max(len(r[c]) for r in rows_) for c in range(len(rows_[0]))]
        def line(c):
            return ("| " + c[0].ljust(w[0]) + " | "
                    + " | ".join(c[i].rjust(w[i]) for i in range(1, len(c)))
                    + " |")
        return "\n".join(
            [line(rows_[0]),
             "|" + "|".join("-" * (x + 2) for x in w) + "|"]
            + [line(r) for r in rows_[1:]]) + "\n"

    def table(key, fmt, scale):
        rows_ = [[""] + [f"{p:g}%" for p in pcts]]
        for n in names:
            row = [LABEL.get(n, n)]
            for p in pcts:
                g = cells.get((n, scale, p))
                row.append(fmt % float(g[key]) if g else "n/a")
            rows_.append(row)
        return render(rows_)

    def stream_table(key, fmt, scale):
        rows_ = [[""] + [f"{p:g}%" for p in s_pcts]]
        for n in s_names:
            row = [LABEL.get(n, n)]
            for p in s_pcts:
                g = stream_cells.get((n, scale, p))
                row.append(fmt % float(g[key]) if g else "n/a")
            rows_.append(row)
        return render(rows_)

    # A cell's outcome is the rc line that follows its "----- B sN pct=P"
    # marker, so a failure is reported with the cell it belongs to rather
    # than as a bare baseline name. Keyed by cell and overwritten as logs are
    # read in chronological order, so a cell that failed once and succeeded
    # on a later run leaves the table rather than haunting it.
    #
    # NOTE 2026-09-28: kept per mode. A log is a streaming sweep or a
    # one-shot sweep, never both, and the marker lines are identical in the
    # two, so pooling their exit codes would let a one-shot timeout delete a
    # perfectly good streaming measurement of the same cell.
    stream_logs = {src for src, _ in stream_rows}
    outcome, s_outcome, cell = {}, {}, None
    for path in paths:
        book = s_outcome if os.path.basename(path) in stream_logs else outcome
        for line in open(path, errors="replace"):
            # The graph token is sNN for R-MAT and a file name for a dataset,
            # so it is matched as an opaque field and normalised the same way
            # the INSERT line's graph= is.
            m = re.match(r"-----\s+(\S+)\s+(\S+)\s+pct=([0-9.]+)", line)
            if m:
                cell = (EMIT.get(m.group(1), m.group(1)),
                        axis_of(m.group(2)), float(m.group(3)))
                continue
            m = re.match(r"rc_(\S+?)=(\S+)\s*$", line)
            if not m or cell is None:
                continue
            code = m.group(2)
            if code == "skipped":
                # A skip never overwrites a real outcome: the reason a cell
                # is skipped is that it was measured to fail, and that
                # measurement is the result worth reporting.
                book.setdefault(cell, "skipped, see run_insertion.sh")
            else:
                book[cell] = None if code == "0" \
                    else EXIT.get(code, "exit " + code)
    # A cell whose most recent attempt failed has no current measurement, so
    # any record still sitting in `cells` for it came from an older log and
    # describes a different build. Drop it: a timeout has to read as a
    # timeout, not as whatever the code used to do before it was fixed.
    # faimGraph is why this exists. Fifteen of its cells timed out after the
    # insertion was repaired, and without this they kept showing numbers from
    # the run where the insertion stored nothing at all.
    for c, why in outcome.items():
        if why:
            cells.pop(c, None)
    for c, why in s_outcome.items():
        if why:
            stream_cells.pop(c, None)

    def failures(book):
        return [(LABEL.get(c[0], c[0]), c[1], "%g%%" % c[2], why)
                for c, why in sorted(book.items(),
                                     key=lambda kv: (axis_order(kv[0][1]),
                                                     kv[0][2], kv[0][0]))
                if why]

    status, s_status = failures(outcome), failures(s_outcome)

    # results.tsv and stream_results.tsv are every row from every log and keep
    # their history on purpose. These two are the one row per cell the tables
    # report, after the minimum over repeats and after a later log has
    # superseded an earlier one, so figures/ never re-derives the rule and
    # cannot re-derive it differently. A cell whose latest attempt failed is
    # already gone from cells and stream_cells, so it is absent here too.
    def write_resolved(path, book, fields):
        with open(path, "w") as f:
            f.write("\t".join(["source_log", "graph_axis"] + fields) + "\n")
            for (b, s, p) in sorted(book, key=lambda k: (k[0], axis_order(k[1]), k[2])):
                g = book[(b, s, p)]
                f.write("\t".join([g.get("source_log", ""), str(s)]
                                  + [g.get(k, "") for k in fields]) + "\n")

    write_resolved(
        os.path.join(out, "resolved.tsv"), cells,
        FIELDS + ["insert_n", "insert_rsd_pct", "insert_ns_per_edge"])
    write_resolved(
        os.path.join(out, "stream_resolved.tsv"), stream_cells,
        STREAM_FIELDS + ["total_ms", "w_first_ms", "w_last_ms", "degrade",
                         "stream_Medges_per_s", "added_MiB", "n_repeats",
                         "insert_ns_per_edge"])

    with open(os.path.join(out, "table.md"), "w") as f:
        f.write("# Insertion cost and footprint growth\n\n")
        f.write("Generated by collect.py from logs/. Do not edit by hand.\n\n")
        f.write("Base graph built in full, then one batch of new edges sized "
                "at the given\npercentage of the base edge count. Columns are "
                "that percentage.\n")
        f.write("\nInsertion times are the MINIMUM over the repeats of "
                "each cell, and throughput\nfollows it. The relative "
                "standard deviation across those repeats is reported\nper "
                "scale so the spread stays visible. Memory is deterministic "
                "and is not\nrepeated.\n")
        f.write("\nA baseline absent at a scale did not build a graph of that "
                "size in the\nmemory-footprint experiment and is excluded by "
                "the run script rather than\nre-measured here.\n")
        for s in scales:
            f.write(f"\n---\n\n## {axis_title(s)}\n")
            f.write("\n### Insertion time, ms\n\n")
            f.write(table("insert_ms", "%.2f", s))
            f.write("\n### Insertion throughput, Medge/s\n\n")
            f.write(table("insert_Medges_per_s", "%.1f", s))
            f.write("\n### Device memory added by the insertion, MiB\n\n")
            f.write(table("delta_MiB", "%.0f", s))
            f.write("\n### Total bytes per edge after insertion\n\n")
            f.write(table("total_B_per_edge", "%.2f", s))
            f.write("\n### Insertion time, relative standard deviation, %\n\n")
            f.write(table("insert_rsd_pct", "%.0f", s))
        if status:
            f.write("\n---\n\n## Cases that did not complete\n\n")
            f.write(render([["baseline", "scale", "batch", "outcome"]]
                           + [list(r) for r in status]))

        if stream_cells:
            f.write("\n---\n\n# Dynamic batching\n\n")
            f.write("The same batch, delivered in windows instead of all at "
                    "once. Each window is\ntimed on its own, so a cell is a "
                    "curve: the structure absorbing window k has\nalready "
                    "absorbed k-1 of them. Columns are still the batch as a "
                    "percentage of\nthe base edge count, and the windows "
                    "divide that batch, they do not multiply it.\n")
            f.write("\nA repeat is the whole sequence of windows and the "
                    "repeat kept is the one with\nthe smallest total, "
                    "matching the one-shot rule. `degrade` is the last "
                    "window's\ntime over the first's: a structure whose cost "
                    "per edge is independent of how\nmuch it already holds "
                    "sits near 1, and anything above that is the price of "
                    "the\nedges already there.\n")
            for s in s_scales:
                f.write(f"\n---\n\n## {axis_title(s)}, streaming\n")
                f.write("\n### Total insertion time over all windows, ms\n\n")
                f.write(stream_table("total_ms", "%.2f", s))
                f.write("\n### First window, ms\n\n")
                f.write(stream_table("w_first_ms", "%.2f", s))
                f.write("\n### Last window, ms\n\n")
                f.write(stream_table("w_last_ms", "%.2f", s))
                f.write("\n### Degradation, last window / first window\n\n")
                f.write(stream_table("degrade", "%.2f", s))
                f.write("\n### Throughput over the whole sequence, Medge/s\n\n")
                f.write(stream_table("stream_Medges_per_s", "%.1f", s))
                f.write("\n### Device memory added over the sequence, MiB\n\n")
                f.write(stream_table("added_MiB", "%.0f", s))
                f.write("\n### Total bytes per edge at the last window\n\n")
                f.write(stream_table("total_B_per_edge", "%.2f", s))
                f.write("\n### Windows per cell\n\n")
                f.write(stream_table("n_windows", "%.0f", s))
            if s_status:
                f.write("\n---\n\n## Streaming cases that did not complete\n\n")
                f.write(render([["baseline", "scale", "batch", "outcome"]]
                               + [list(r) for r in s_status]))

    print(f"{len(rows)} one-shot and {len(stream_rows)} window measurements "
          f"-> results/results.tsv, results/stream_results.tsv, "
          f"results/table.md")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(
        os.path.abspath(__file__)))
