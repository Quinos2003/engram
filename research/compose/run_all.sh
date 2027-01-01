#!/bin/sh
# Rerun the whole study. Every step skips work whose rows are already in
# results/, so an interrupted run continues where it stopped. Delete
# results/*.jsonl to start from nothing.
set -e
cd "$(dirname "$0")"
PY=../../runtime/.venv/bin/python
step() {
    start=$(date +%s)
    "$PY" "$@" > /dev/null
    echo "$* $(( $(date +%s) - start ))s" | tee -a results/durations.txt
}
mkdir -p results
"$PY" check.py
step part1.py 1.5B
step part2.py 1.5B
step part3.py 1.5B
step timing.py 1.5B
step diag.py 1.5B
step part1.py 0.5B 0.5
step part2.py 0.5B A,B,H
step diag.py 0.5B
"$PY" report.py > /dev/null
