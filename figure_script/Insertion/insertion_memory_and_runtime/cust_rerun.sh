#!/usr/bin/env bash
# The six cuStinger cells that failed on the 32-bit overflows in its
# allocator and memcpy wrappers, now patched. See the NOTE blocks in
# cuStinger/src/alloc.cu and include/cuStingerDefs.hpp.
cd /raid/jnke/time-series/dynamic_graphs/IPDPS/figure_script/Insertion/insertion_memory_and_runtime
./run_insertion.sh --baselines "CUSTINGER" --scales "23" --pcts "80"       --cap 300
./run_insertion.sh --baselines "CUSTINGER" --scales "24" --pcts "40 80"    --cap 300
./run_insertion.sh --baselines "CUSTINGER" --scales "25" --pcts "20 40 80" --cap 300
echo "CUST_RERUN_DONE"
