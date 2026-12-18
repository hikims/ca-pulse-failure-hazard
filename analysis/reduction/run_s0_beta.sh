#!/bin/bash
# Rerun of the normal-form coefficients along the pulse branch for beta = B (Table 2 and every predicted rate).
# Sections = the q values in the second column of the stored table s0branch_bB.txt (q from about -0.5 to +0.67 since
# 2026-12-17; the tables of the first manuscript version, q from -0.30 to +0.28, are kept as s0branch_bB_v1.txt).
# s0_audit.py writes the Jacobian of the co-moving linearisation at each saved Newton profile
# (deterministic/continuation/results/betaB/prof) into a scratch folder and computes lambda_1, g and S_eff; the new table is compared
# with the stored one and kept as s0branch_bB_rerun.txt.
# usage: ./run_s0_beta.sh B          (PY = python with numpy and scipy, default python3)
set -e
cd "$(dirname "$0")"
B=$1
PY=${PY:-python3}
QS=$(grep -v '^#' "s0branch_b$B.txt" | awk '{printf "%s%s", (NR > 1 ? "," : ""), $2}')
BETA=$B QS=$QS CUT=3 OUT="s0branch_b${B}_rerun.txt" OPENBLAS_NUM_THREADS=1 $PY s0_audit.py > /dev/null
# columns 1-6 (tag, q, lambda_1, branch slope, g, S_eff) are compared; columns 7-8 (second slowest eigenvalue, a
# diagnostic from an iterative eigensolver with a random start vector) change slightly from run to run.
if cmp -s <(grep -v '^#' "s0branch_b$B.txt" | cut -d' ' -f1-6) <(grep -v '^#' "s0branch_b${B}_rerun.txt" | cut -d' ' -f1-6); then
    echo "beta $B: columns 1-6 identical to the stored s0branch_b$B.txt"
else
    echo "beta $B: rerun differs from the stored table; see diff s0branch_b$B.txt s0branch_b${B}_rerun.txt"
fi
