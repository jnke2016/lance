#!/usr/bin/env bash
cd /raid/jnke/time-series/dynamic_graphs/IPDPS/figure_script/Insertion/insertion_memory_and_runtime
# LANCE: every cell, the whole row was measured with skip_present=true.
./run_insertion.sh --baselines "MOLT"      --scales "22 23 24 25 26 27"
# Gunrock: every cell, the whole row was measured with the presence probe on.
./run_insertion.sh --baselines "GUNROCK"   --scales "22 23 24 25 26"
# cuStinger: only the cells that hit the int32 pos overflow.
./run_insertion.sh --baselines "CUSTINGER" --scales "23" --pcts "80"
./run_insertion.sh --baselines "CUSTINGER" --scales "24" --pcts "40 80"
./run_insertion.sh --baselines "CUSTINGER" --scales "25" --pcts "20 40 80"
# Hornet: only the cells that hit the int byte-count overflow.
./run_insertion.sh --baselines "HORNET"    --scales "25" --pcts "80"
./run_insertion.sh --baselines "HORNET"    --scales "26" --pcts "80"
echo "RERUN_CHAIN_DONE"
