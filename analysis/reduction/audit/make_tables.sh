#!/bin/bash
# Coefficient tables of the predictor audit (MATCOM revision, 2026-12-17), all with the seeded Arnoldi start
# (s0_audit.py default V0 = rand:1).  The adopted tables s0branch_bB.txt are copies of audit/bB_ext_rand1.txt.
cd "$(dirname "$0")/.."
EXT="-0.5,-0.45,-0.4,-0.35,0.32,0.37,0.42,0.47,0.52,0.57,0.62,0.67"
qs() { grep -v '^#' "s0branch_b${1}_v1.txt" | awk '{printf "%s%s", (NR > 1 ? "," : ""), $2}'; }
export OPENBLAS_NUM_THREADS=1
for B in 9 10 11 12; do
    for V in rand:1 rand:2; do
        BETA=$B QS="$(qs $B),$EXT" V0=$V OUT="audit/b${B}_ext_${V/:/}.txt" python3 s0_audit.py > /dev/null &
    done
    BETA=$B QS="$(qs $B),$EXT" CUT=6 OUT="audit/b${B}_cut6.txt" python3 s0_audit.py > /dev/null &
done
BETA=10 QS="$(qs 10),$EXT" PROFDIR="$PWD/../../deterministic/continuation/results/beta10/prof_dx=0.025_L=300" \
    BRANCH="$PWD/../../deterministic/continuation/results/beta10/branch_dx=0.025_L=300.csv" OUT=audit/b10_dx0.025.txt python3 s0_audit.py > /dev/null &
PAR="epsH=1500" BETA=10 QS="$(qs 10),$EXT" PROFDIR="$PWD/../../deterministic/continuation/results/eps1500/prof" \
    BRANCH="$PWD/../../deterministic/continuation/results/eps1500/branch_dx=0.05_L=300.csv" OUT=s0branch_eps1500.txt python3 s0_audit.py > /dev/null &
wait
for B in 9 10 11 12; do cp "audit/b${B}_ext_rand1.txt" "s0branch_b$B.txt"; done
echo tables done
