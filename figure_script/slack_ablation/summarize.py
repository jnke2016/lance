#!/usr/bin/env python3
# Summarize a slack_ablation div<N> run across the three op log trees.
# Usage: summarize.py <div> [<div> ...]
import re, sys, os, glob

ROOT = os.path.dirname(os.path.abspath(__file__))
FIG  = os.path.abspath(os.path.join(ROOT, ".."))
INS  = os.path.join(FIG, "Insertion/insertion_memory_and_runtime/logs/slack_ablation")
SCN  = os.path.join(FIG, "scan/scan_after_insertion/logs/slack_ablation")
LOK  = os.path.join(FIG, "lookup/lookup_after_insertion/logs/slack_ablation")
DS   = ["s25", "soc-twitter"]

def kv(line):
    return dict(re.findall(r'(\w+)=(-?[\d.]+)', line))

def insert_summary(div, ds):
    # min over reps of sum(insert_ms) across the 10 stream windows; warmup rep=0 skipped
    path = os.path.join(INS, f"div{div}", f"div{div}_insert_{ds}.log")
    if not os.path.exists(path): return None
    reps, cur, rep = [], 0.0, None
    warm = True
    last_total = None
    with open(path) as f:
        for ln in f:
            m = re.match(r'----- rep=(\d+)', ln)
            if m:
                if rep is not None and not warm: reps.append(cur)
                rep = int(m.group(1)); cur = 0.0; warm = (rep == 0)
                continue
            if ln.startswith("STREAM") and not warm:
                d = kv(ln); cur += float(d.get("insert_ms", 0))
                last_total = float(d.get("total_MiB", last_total or 0))
    if rep is not None and not warm: reps.append(cur)
    return (min(reps) if reps else None, last_total)

def scan_summary(div, ds):
    path = os.path.join(SCN, f"div{div}", f"div{div}_scan_{ds}.log")
    if not os.path.exists(path): return None
    scans, prof = [], None
    with open(path) as f:
        for ln in f:
            if ln.startswith("SCAN"):
                scans.append(float(kv(ln).get("scan_ms", 0)))
            if ln.startswith("PROFILE"):
                d = kv(ln)
                prof = (float(d.get("leaf_MiB",0)), float(d.get("total_MiB",0)),
                        float(d.get("B_per_edge",0)), float(d.get("fill",0)))
    return (min(scans) if scans else None, prof)

def median(xs):
    xs = sorted(xs); n = len(xs)
    if n == 0: return None
    return xs[n//2] if n % 2 else 0.5*(xs[n//2-1]+xs[n//2])

def lookup_summary(div, ds):
    # robust metric: per (mode, window) take MIN over repeats (strips the
    # fixed per-run contamination), then MEDIAN over windows (strips the
    # window-size skew / near-empty quiet windows). Per mode.
    out = {}
    for dr in ["edge", "vertex"]:
        path = os.path.join(LOK, f"div{div}", f"div{div}_lookup_{ds}_{dr}_p50.log")
        if not os.path.exists(path): continue
        # per mode: {window -> min ns over repeats}
        perwin = {}
        with open(path) as f:
            for ln in f:
                if not ln.startswith("LOOKUP"): continue
                mode = re.search(r'baseline=MOLT_(\w+)', ln).group(1)
                d = kv(ln)
                w = int(float(d.get("w", -1))); ns = float(d.get("ns_per_query", 1e9))
                perwin.setdefault(mode, {})
                perwin[mode][w] = min(perwin[mode].get(w, 1e18), ns)
        out[dr] = {m: median(list(v.values())) for m, v in perwin.items()}
    return out

for div in sys.argv[1:]:
    print(f"\n================= div={div}  (delta = 1/{div}) =================")
    for ds in DS:
        print(f"\n--- {ds} ---")
        ins = insert_summary(div, ds)
        if ins: print(f"  insert  : best-of-N sum insert_ms = {ins[0]:.3f} ms   (pool total_MiB={ins[1]})")
        scn = scan_summary(div, ds)
        if scn and scn[1]:
            print(f"  scan    : min scan_ms = {scn[0]:.3f} ms")
            print(f"  memory  : leaf_MiB={scn[1][0]:.1f}  total_MiB={scn[1][1]:.1f}  B_per_edge={scn[1][2]:.3f}  fill={scn[1][3]:.4f}")
        lok = lookup_summary(div, ds)
        for dr, modes in lok.items():
            s = "  ".join(f"{m}={v:.3f}" for m,v in sorted(modes.items()))
            print(f"  lookup {dr:6s}: min ns/query  {s}")
