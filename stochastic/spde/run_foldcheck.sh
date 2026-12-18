#!/bin/bash
# fine-grid check of the simulator's own fold (dt = 0.005): hscheme=2 (deterministic mean update) and
# hscheme=1 (binomial) at rho = 1e9, alpha = own fold -0.0006 ... +0.0006 in steps of 0.00005, Tmax = 3000.
# usage: ./run_foldcheck.sh B cstar fold   -> results/foldcheck_b$B/hs{1,2}_a*.log
cd "$(dirname "$0")"
B=$1
CS=$2
AF=$3
PD=../../deterministic/continuation/results/beta$B/prof
OUT=results/foldcheck_b$B
mkdir -p $OUT
for hs in 2 1; do
    for j in $(seq 0 24); do
        a=$(awk -v s=$AF -v j=$j 'BEGIN{printf "%.6f", s - 0.0006 + 0.00005 * j}')
        read pf pa pc < <(python3 pick_prof.py $PD $a $CS)
        ./spde prof=$pf alpha=$a beta=$B rho=1e9 nrep=2 Tmax=3000 hscheme=$hs out=$OUT/hs${hs}_a$a > $OUT/hs${hs}_a$a.log 2>&1 &
    done
done
wait
echo done
