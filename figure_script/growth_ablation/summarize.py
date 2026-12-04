#!/usr/bin/env python3
# Summarize the new-level growth-factor ablation across the three op log trees.
# g=2 is the all-defaults point, identical to the slack study's div8 run, so it
# is read from there rather than re-run.
#   usage: summarize.py            # all of 1.5 2 3 4
#          summarize.py 1.5 3
import re, os, sys

ROOT = os.path.dirname(os.path.abspath(__file__))
FIG  = os.path.abspath(os.path.join(ROOT, ".."))
DS   = [("s25", "25-16"), ("soc-twitter", "ST")]
FACTORS = sys.argv[1:] or ["1.5", "2", "3", "4"]

# (sub-tree, per-factor-dir, file-stem) for each factor. g=2 lives in slack/div8.
def loc(factor):
    if factor == "2":
        return ("slack_ablation", "div8", "div8")
    tag = "g" + factor.replace(".", "p")
    return ("growth_ablation", tag, tag)

def P(op, factor):
    tree = {"insert": "Insertion/insertion_memory_and_runtime/logs",
            "scan":   "scan/scan_after_insertion/logs",
            "lookup": "lookup/lookup_after_insertion/logs"}[op]
    sub, d, stem = loc(factor)
    return os.path.join(FIG, tree, sub, d), stem

def kv(line):
    return dict(re.findall(r'(\w+)=(-?[\d.]+)', line))

def median(xs):
    xs = sorted(xs); n = len(xs)
    if not n: return None
    return xs[n//2] if n % 2 else 0.5*(xs[n//2-1]+xs[n//2])

def insert_summary(factor, ds):
    base, stem = P("insert", factor)
    path = os.path.join(base, f"{stem}_insert_{ds}.log")
    if not os.path.exists(path): return None
    reps, cur, rep, warm, last = [], 0.0, None, True, None
    with open(path) as f:
        for ln in f:
            m = re.match(r'----- rep=(\d+)', ln)
            if m:
                if rep is not None and not warm: reps.append(cur)
                rep = int(m.group(1)); cur = 0.0; warm = (rep == 0); continue
            if ln.startswith("STREAM") and not warm:
                d = kv(ln); cur += float(d.get("insert_ms", 0))
                last = float(d.get("total_MiB", last or 0))
    if rep is not None and not warm: reps.append(cur)
    return (min(reps) if reps else None, last)

def scan_summary(factor, ds):
    base, stem = P("scan", factor)
    path = os.path.join(base, f"{stem}_scan_{ds}.log")
    if not os.path.exists(path): return None
    scans, prof = [], None
    with open(path) as f:
        for ln in f:
            if ln.startswith("SCAN"): scans.append(float(kv(ln).get("scan_ms", 0)))
            if ln.startswith("PROFILE"):
                d = kv(ln)
                prof = (float(d.get("leaf_MiB",0)), float(d.get("total_MiB",0)),
                        float(d.get("B_per_edge",0)), float(d.get("fill",0)))
    return (min(scans) if scans else None, prof)

def lookup_scalar(factor, ds):
    # per window: min over repeats AND probe modes; median over windows; then
    # mean of edge & vertex draws. This is the plot's "fastest probe" number.
    base, stem = P("lookup", factor)
    per_draw = []
    for dr in ["edge", "vertex"]:
        path = os.path.join(base, f"{stem}_lookup_{ds}_{dr}_p50.log")
        if not os.path.exists(path): continue
        perwin = {}
        with open(path) as f:
            for ln in f:
                if not ln.startswith("LOOKUP"): continue
                d = kv(ln)
                w = int(float(d.get("w", -1))); ns = float(d.get("ns_per_query", 1e9))
                perwin[w] = min(perwin.get(w, 1e18), ns)
        med = median(list(perwin.values()))
        if med is not None: per_draw.append(med)
    return sum(per_draw)/len(per_draw) if per_draw else None

hdr = f"{'g':>4} | {'B/edge':>7} {'fill':>6} {'poolMiB':>8} | {'insert':>8} | {'lookup':>7} | {'scan':>6}"
for ds, lab in DS:
    print(f"\n================= {lab} ({ds}) =================")
    print(hdr); print("-"*len(hdr))
    for factor in FACTORS:
        ins = insert_summary(factor, ds)
        scn = scan_summary(factor, ds)
        lok = lookup_scalar(factor, ds)
        bpe = fill = pool = ins_ms = scan_ms = float("nan")
        if scn and scn[1]: _, _, bpe, fill = scn[1]; scan_ms = scn[0]
        if ins: ins_ms, pool = ins[0], ins[1]
        lok = lok if lok is not None else float("nan")
        print(f"{factor:>4} | {bpe:7.2f} {fill:6.3f} {pool:8.1f} | {ins_ms:8.3f} | {lok:7.3f} | {scan_ms:6.3f}")
