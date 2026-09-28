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

# LANCE first; the rest ordered as in the footprint experiment.
ORDER = ["MOLT", "Hornet", "cuStinger", "faimGraph", "Gunrock", "GPMA", "LPMA"]
LABEL = {"MOLT": "LANCE"}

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
    rows = []
    for path in sorted(glob.glob(os.path.join(root, "logs", "*.log"))):
        for line in open(path, errors="replace"):
            if not line.startswith("INSERT"):
                continue
            g = dict(re.findall(r'(\w+)=("[^"]*"|\S+)', line))
            rows.append((os.path.basename(path),
                         {k: g.get(k, "").strip('"') for k in FIELDS}))

    out = os.path.join(root, "results")
    os.makedirs(out, exist_ok=True)

    with open(os.path.join(out, "results.tsv"), "w") as f:
        f.write("\t".join(["source_log"] + FIELDS) + "\n")
        for src, g in rows:
            f.write("\t".join([src] + [g[k] for k in FIELDS]) + "\n")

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
        m = re.search(r"rmat s(\d+)", g["graph"])
        if not m:
            continue
        s, p = int(m.group(1)), float(g["pct"])
        scales.add(s)
        pcts.add(p)
        key = (g["baseline"], s, p)
        # A later log replaces an earlier one outright rather than pooling
        # with it, so re-running a cell supersedes its old measurements.
        if key not in groups or groups[key][0] != src:
            groups[key] = (src, [])
        groups[key][1].append(g)

    for key, (_, reps) in groups.items():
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
        cells[key] = g
    scales, pcts = sorted(scales), sorted(pcts)
    names = [n for n in ORDER if any((n, s, p) in cells
                                     for s in scales for p in pcts)]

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

    # A cell's outcome is the rc line that follows its "----- B sN pct=P"
    # marker, so a failure is reported with the cell it belongs to rather
    # than as a bare baseline name. Keyed by cell and overwritten as logs are
    # read in chronological order, so a cell that failed once and succeeded
    # on a later run leaves the table rather than haunting it.
    outcome, cell = {}, None
    for path in sorted(glob.glob(os.path.join(root, "logs", "*.log"))):
        for line in open(path, errors="replace"):
            m = re.match(r"-----\s+(\S+)\s+s(\d+)\s+pct=([0-9.]+)", line)
            if m:
                cell = (EMIT.get(m.group(1), m.group(1)),
                        int(m.group(2)), float(m.group(3)))
                continue
            m = re.match(r"rc_(\S+?)=(\S+)\s*$", line)
            if not m or cell is None:
                continue
            code = m.group(2)
            if code == "skipped":
                # A skip never overwrites a real outcome: the reason a cell
                # is skipped is that it was measured to fail, and that
                # measurement is the result worth reporting.
                outcome.setdefault(cell, "skipped, see run_insertion.sh")
            else:
                outcome[cell] = None if code == "0" \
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

    status = [(LABEL.get(c[0], c[0]), "s%d" % c[1], "%g%%" % c[2], why)
              for c, why in sorted(outcome.items(), key=lambda kv: kv[0][1:])
              if why]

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
            f.write(f"\n---\n\n## Scale {s}\n")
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

    print(f"{len(rows)} measurements -> results/results.tsv, results/table.md")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(
        os.path.abspath(__file__)))
