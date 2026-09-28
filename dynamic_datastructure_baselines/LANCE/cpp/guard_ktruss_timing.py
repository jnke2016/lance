#!/usr/bin/env python3
import re, sys

path = "src/community/k_truss_impl.cuh"
with open(path) as f:
    lines = f.readlines()

# ---------------------------------------------------------------------------
# 1) Insert the KTRUSS_DEBUG_TIMING flag right after the sg_disable flag block.
# ---------------------------------------------------------------------------
anchor = "(std::atoi(_ktruss_sg_disable_forced_recount_env) != 0);"
flag_block = [
    "\n",
    "  // Debug/timing instrumentation gate (RUNTIME). The peel loop is heavily instrumented with\n",
    "  // per-iteration handle sync + steady_clock timers + stderr prints. Those syncs stall the\n",
    "  // stream every sub-step every iteration and cost real time. Gate them all behind this flag,\n",
    "  // default FALSE (no per-iteration syncs/prints in production). The coarse phase timers\n",
    "  // ([k_truss] k1_core, dodg, initial_triangle_count, decompress, symmetrize, total) live\n",
    "  // OUTSIDE the loop and stay on. Set KTRUSS_DEBUG_TIMING=1 to re-enable per-iter timing.\n",
    "  const char* _ktruss_debug_timing_env = std::getenv(\"KTRUSS_DEBUG_TIMING\");\n",
    "  bool const ktruss_debug_timing =\n",
    "    (_ktruss_debug_timing_env != nullptr) && (std::atoi(_ktruss_debug_timing_env) != 0);\n",
]
ai = None
for i, l in enumerate(lines):
    if anchor in l:
        ai = i
        break
if ai is None:
    sys.exit("anchor not found")
if "KTRUSS_DEBUG_TIMING" not in "".join(lines):
    lines[ai + 1:ai + 1] = flag_block

# ---------------------------------------------------------------------------
# 2) Find the peel `while (true) {` loop and brace-match its body.
# ---------------------------------------------------------------------------
def code_only(s):
    s = re.sub(r'"(\\.|[^"\\])*"', '""', s)     # blank out string literals
    s = re.sub(r"'(\\.|[^'\\])*'", "''", s)     # blank out char literals
    s = re.sub(r'//.*', '', s)                    # drop line comments
    return s

start = None
for i, l in enumerate(lines):
    if l.strip() == "while (true) {":
        start = i
        break
if start is None:
    sys.exit("while(true) loop not found")

depth = 0
end = None
for i in range(start, len(lines)):
    c = code_only(lines[i])
    depth += c.count("{") - c.count("}")
    if i > start and depth == 0:
        end = i
        break
if end is None:
    sys.exit("loop end not found")

# ---------------------------------------------------------------------------
# 3) Guard in-loop timing syncs and debug prints.
# ---------------------------------------------------------------------------
GUARD = "if (ktruss_debug_timing) "
n_sync = 0
n_print = 0
for i in range(start + 1, end):
    l = lines[i]
    stripped = l.strip()
    if stripped.startswith("//"):
        continue
    if "ktruss_debug_timing" in l:
        continue
    indent = l[:len(l) - len(l.lstrip())]
    rest = l.lstrip()
    # Rule A: timing sync (bare synchronize immediately followed by a now()).
    if stripped == "handle.get_stream().synchronize();":
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if "steady_clock::now()" in nxt:
            lines[i] = indent + GUARD + rest
            n_sync += 1
            continue
    # Rule B: debug print.
    if rest.startswith("fprintf(stderr,"):
        lines[i] = indent + GUARD + rest
        n_print += 1
        continue

with open(path, "w") as f:
    f.writelines(lines)

print(f"loop lines {start+1}..{end+1}; guarded {n_sync} syncs, {n_print} prints")
