#!/usr/bin/env python3
"""Turn the FOOTPRINT lines in logs/ into results/results.tsv and table.md.

Every benchmark prints one line per structure in the format defined by
LANCE/cpp/tests/benchmarks/footprint_report.h, so collecting a sweep is
parsing, never transcription. Run with the directory holding logs/ as the
only argument.

REPLACES collect.py, 2026-09-28, for two bugs that both silently reported
superseded numbers. Neither was visible in the output, which is why the
provenance table at the bottom of table.md is now written on every run.

  1. Logs were ordered by `sorted(glob(...))`, and "a later log wins" was
     taken to follow from the filename. It does not: sweep_all.log and
     sweep_hi.log sort AFTER sweep_20260928_115731.log, because '2' < 'a'.
     The September 25 rows therefore beat today's for MOLT at s22, s24, s25
     and s26. Logs are now ordered by mtime, which is what "later" meant.

  2. The summary tables took the MINIMUM device_MiB over every log, to pick
     the cheapest of Gunrock's load factors. That also let a stale LANCE
     configuration win on price: the pre-partition rows are smaller in
     `device` and would be chosen over the current build forever. A knob is
     resolved only AFTER supersession now, and only among rows that survive
     it, so a configuration change cannot be outbid by the version it
     replaced.

Only `device` is tabulated, and the reason is in README.md: it is
cudaMemGetInfo before and after, the one number the GPU agrees with. `used`
is what a structure says it holds, which several baselines cannot report and
compute from their allocation policy instead, so it is a model for them and a
measurement for others and the two must not share a table.
"""

import glob
import os
import re
import sys

FIELDS = [
    "baseline", "graph", "V", "E", "build_ms",
    "used_MiB", "reserved_MiB", "device_MiB",
    "used_B_per_edge", "reserved_B_per_edge", "device_B_per_edge", "note",
]

# Smallest footprint first, so a partial sweep still reads sensibly.
ORDER = ["cuGraphCSR", "MOLT", "Hornet", "cuStinger", "faimGraph",
         "Gunrock", "GPMA", "LPMA"]


def scale_of(graph):
    m = re.search(r"rmat s(\d+)", graph)
    return int(m.group(1)) if m else None


def logs_oldest_first(root):
    paths = [p for p in glob.glob(os.path.join(root, "logs", "*.log"))
             if not os.path.basename(p).startswith("build_")]
    return sorted(paths, key=lambda p: (os.path.getmtime(p), os.path.basename(p)))


def setting_of(note):
    """The one tuning knob in this sweep. Returns the display suffix and the
    raw value, or ("", None) for a structure run at its default."""
    m = re.search(r"load_factor=([0-9.]+)", note)
    if m and m.group(1) != "0.70":
        return f" (lf {m.group(1)})", m.group(1)
    return "", None


def main(root):
    rows = []
    for path in logs_oldest_first(root):
        src = os.path.basename(path)
        for line in open(path, errors="replace"):
            if not line.startswith("FOOTPRINT"):
                continue
            g = dict(re.findall(r'(\w+)=("[^"]*"|\S+)', line))
            rows.append((src, {k: g.get(k, "").strip('"') for k in FIELDS}))

    out = os.path.join(root, "results")
    os.makedirs(out, exist_ok=True)

    with open(os.path.join(out, "results.tsv"), "w") as f:
        f.write("\t".join(["source_log"] + FIELDS) + "\n")
        for src, g in rows:
            f.write("\t".join([src] + [g[k] for k in FIELDS]) + "\n")

    # One cell per (structure at a setting, scale). rows is oldest first, so
    # the last assignment is the newest log and supersession is plain
    # overwriting. cells carries the source log so the choice is auditable.
    cells, edges = {}, {}
    for src, g in rows:
        s = scale_of(g["graph"])
        if s is None:
            continue
        suffix, _ = setting_of(g["note"])
        cells[(g["baseline"] + suffix, s)] = (g, src)
        edges[s] = int(g["E"])

    # Now, and only now, resolve the knob: the cheapest setting that survived
    # supersession. Gunrock's default 0.70 holds to s25, then exhausts its
    # shared 1 GiB slab pool, and 0.50 is the largest factor that completes
    # at s26.
    best = {}
    for (name, s), (g, src) in cells.items():
        _, lf = setting_of(g["note"])
        key = (g["baseline"], s)
        prev = best.get(key)
        if prev is None or float(g["device_MiB"]) < float(prev[0]["device_MiB"]):
            best[key] = (g, lf, src)

    # results.tsv is every row from every log and keeps its stale history on
    # purpose. resolved.tsv is the one cell per structure and scale that the
    # tables report, so a figure never has to re-derive the rule and cannot
    # re-derive it differently. figures/plot_inflation.py reads this.
    with open(os.path.join(out, "resolved.tsv"), "w") as f:
        f.write("\t".join(["source_log", "load_factor"] + FIELDS) + "\n")
        for (name, s) in sorted(best, key=lambda k: (k[0], k[1])):
            g, lf, src = best[(name, s)]
            f.write("\t".join([src, lf or ""] + [g[k] for k in FIELDS]) + "\n")

    scales = sorted(edges)
    names = [n for n in ORDER if any((n, s) in cells for s in scales)]
    names += sorted({n for (n, _) in cells} - set(names))

    def render(rows_):
        """Markdown table with the pipes aligned, so the grid is readable as
        plain text and not only after a renderer has had it. rows_[0] is the
        header; the separator is inserted here."""
        w = [max(len(r[c]) for r in rows_) for c in range(len(rows_[0]))]
        sep = ["-" * x for x in w]

        def line(cells_):
            out_ = [cells_[0].ljust(w[0])]
            # numbers right-align, the label column left-aligns
            out_ += [cells_[c].rjust(w[c]) for c in range(1, len(cells_))]
            return "| " + " | ".join(out_) + " |"

        return "\n".join(
            [line(rows_[0]), "|" + "|".join(f"-{s}-" for s in sep) + "|"]
            + [line(r) for r in rows_[1:]]) + "\n"

    def header():
        return [[""] + [f"s{s}" for s in scales],
                ["edges"] + [f"{edges[s]/1e6:.1f}M" for s in scales]]

    def table(key, fmt):
        rows_ = header()
        for n in names:
            row = [n]
            for s in scales:
                hit = cells.get((n, s))
                row.append(fmt % float(hit[0][key]) if hit else "n/a")
            rows_.append(row)
        return render(rows_)

    # An n/a is not self-explaining: out of memory, a timeout and a cell that
    # was never attempted are three different claims. The exit codes the
    # sweeps recorded say which.
    EXIT = {
        "0": "ok", "1": "error exit", "124": "exceeded the cap",
        "134": "SIGABRT (out of memory)", "139": "SIGSEGV (after OOM)",
    }
    status = []
    for path in logs_oldest_first(root):
        for line in open(path, errors="replace"):
            m = re.match(r"rc_(\S+?)=(\d+)\s*$", line)
            if m and m.group(2) != "0":
                status.append((os.path.basename(path), m.group(1),
                               EXIT.get(m.group(2), "exit " + m.group(2))))

    bnames = [n for n in ORDER if any((n, s) in best for s in scales)]
    bnames += sorted({n for (n, _) in best} - set(bnames))

    def summary(key, fmt):
        rows_ = header()
        for n in bnames:
            row = [n]
            for s in scales:
                hit = best.get((n, s))
                if not hit:
                    row.append("n/a")
                    continue
                g, lf, _ = hit
                v = fmt % float(g[key])
                # annotate only where the setting is not the structure's default
                if lf is not None:
                    v += f" (lf {lf})"
                row.append(v)
            rows_.append(row)
        return render(rows_)

    def inflation():
        base = {s: float(best[("cuGraphCSR", s)][0]["device_B_per_edge"])
                for s in scales if ("cuGraphCSR", s) in best}
        rows_ = [[""] + [f"s{s}" for s in scales],
                 ["CSR B/edge"] + [f"{base[s]:.2f}" if s in base else "n/a"
                                   for s in scales]]
        for n in bnames:
            if n == "cuGraphCSR":
                continue
            row = [n]
            for s in scales:
                hit = best.get((n, s))
                row.append(f"{float(hit[0]['device_B_per_edge'])/base[s]:.2f}x"
                           if hit and s in base else "n/a")
            rows_.append(row)
        return render(rows_)

    def provenance():
        """Which log every summary cell came from. This is the check that the
        supersession rule did what it claims, and it is why the two bugs
        collect.py had are not silent now."""
        rows_ = [[""] + [f"s{s}" for s in scales]]
        for n in bnames:
            row = [n]
            for s in scales:
                hit = best.get((n, s))
                row.append(hit[2] if hit else "n/a")
            rows_.append(row)
        return render(rows_)

    with open(os.path.join(out, "table.md"), "w") as f:
        f.write("# Memory footprint after graph creation\n\n")
        f.write("Generated by make_tables.py from logs/. Do not edit by hand.\n\n")
        f.write("Cells are resolved per structure and setting by log mtime, "
                "newest wins, and\nonly then is a tuning knob resolved to its "
                "cheapest surviving setting. The\nprovenance table at the "
                "bottom names the log behind every summary cell.\n\n")

        f.write("## Summary: device MiB, best setting per cell\n\n")
        f.write("One row per structure. Where a structure has a tuning knob,\n"
                "the cheapest setting that completed is shown, marked when it "
                "is not the\ndefault. Gunrock is the only such case: its "
                "default load factor 0.70 holds to\ns25, then exhausts its "
                "shared 1 GiB slab pool, and 0.50 is the largest factor\nthat "
                "still completes at s26 (0.60 does not).\n\n")
        f.write(summary("device_MiB", "%.0f"))

        f.write("\n## Summary: bytes per edge, best setting per cell\n\n")
        f.write(summary("device_B_per_edge", "%.2f"))

        # The survey's own metric, so our numbers sit directly beside theirs.
        f.write("\n## Summary: inflation against compact CSR\n\n")
        f.write("Device bytes per edge divided by the static CSR's, which is "
                "the metric\nFigure 10 of the VLDB survey reports.\n\n")
        f.write(inflation())
        f.write("\nGunrock's figure is not directly comparable to the "
                "unweighted rows: its\nunweighted backend is a stub, so it "
                "stores a value beside every neighbour and\nits `used` is 8 B "
                "per edge against MOLT's 4. See README.md.\n")

        f.write("\n---\n\n# All measurements\n\n")
        f.write("## Device MiB (cudaMemGetInfo delta around the build)\n\n")
        f.write(table("device_MiB", "%.0f"))
        f.write("\n## Bytes per edge (device)\n\n")
        f.write(table("device_B_per_edge", "%.2f"))
        f.write("\n## Build time, ms\n\n")
        f.write(table("build_ms", "%.0f"))

        f.write("\n## Why cells are n/a\n\n")
        if status:
            f.write(render([["case", "outcome", "log"]]
                           + [[c, w, s] for s, c, w in status]))
        f.write("\nAnything absent from both the tables above and this list "
                "was not attempted. cuStinger above s25 is the one such case: "
                "it aborts at s26 and was not run at s27, so that cell is "
                "untested rather than known to fail.\n")

        f.write("\n## Provenance: the log behind every summary cell\n\n")
        f.write(provenance())

    print(f"{len(rows)} measurements -> results/results.tsv, results/table.md")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(
        os.path.abspath(__file__)))
