#!/bin/bash
# deterministic fold of the simulator itself (hscheme=2 = mean of the binomial scheme, dt = 0.005) at another beta.
# usage: ./run_beta_fold.sh B cstar alphastar   -> results/detfold_b$B/a*.log
cd "$(dirname "$0")"
B=$1
CS=$2
AS=$3
PD=../../deterministic/continuation/results/beta$B/prof
OUT=results/detfold_b$B
mkdir -p $OUT
for j in $(seq 0 29); do
    a=$(awk -v s=$AS -v j=$j 'BEGIN{printf "%.6f", s - 0.002 + 0.0005 * j}')
    read pf pa pc < <(python3 pick_prof.py $PD $a $CS)
    ./spde prof=$pf alpha=$a beta=$B rho=1e12 nrep=2 Tmax=1000 hscheme=2 out=$OUT/a$a > $OUT/a$a.log 2>&1 &
done
wait
echo done
