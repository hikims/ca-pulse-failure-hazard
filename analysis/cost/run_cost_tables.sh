#!/bin/bash
# Cost of the coefficient tables of the adopted predictor (MATCOM revision, 2026-12-17): the Jacobians at the 35
# profiles of s0branch_b10.txt and g, S_eff along the branch (s0_audit.py), on one core of Seo-103 (JOBS=1,
# OPENBLAS_NUM_THREADS=1).  Replaces the rows "Jacobians, 23 profiles" and "g and S_eff, 23 profiles" of the first
# version (run_cost.sh).  The new table is compared with the stored one (columns 1-6).
# usage (on Seo-103, when the machine is otherwise idle): ./run_cost_tables.sh
cd "$(dirname "$0")"
HERE=$(pwd)
R=$HERE/results
mkdir -p "$R"
PY=~/venvs/sci/bin/python
cd ../../analysis/reduction
QS=$(grep -v '^#' s0branch_b10.txt | awk '{printf "%s%s", (NR > 1 ? "," : ""), $2}')
echo "# s0_audit timing (Seo-103, $(date "+%Y-%m-%d %H:%M:%S %Z"), load $(cut -d' ' -f1-3 /proc/loadavg))" >> "$R/cost.txt"
BETA=10 QS=$QS CUT=3 JOBS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OUT="$R/s0branch_b10_timed.txt" \
    SCR="$R/jac_timed" taskset -c 0 /usr/bin/time -f "s0_audit_1core %e %U %S" -a -o "$R/cost.txt" \
    $PY s0_audit.py > "$R/s0_audit_timed.out" 2>&1
grep "^timing" "$R/s0_audit_timed.out" >> "$R/cost.txt"
if cmp -s <(grep -v '^#' s0branch_b10.txt | cut -d' ' -f1-6) <(grep -v '^#' "$R/s0branch_b10_timed.txt" | cut -d' ' -f1-6); then
    echo "s0_audit output identical to the stored table (columns 1-6)" >> "$R/cost.txt"
else
    echo "s0_audit output DIFFERS from the stored table" >> "$R/cost.txt"
fi
