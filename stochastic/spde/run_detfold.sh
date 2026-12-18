#!/bin/bash
# noise-free fold of the SPDE discretisation with the Euler (chemical-Langevin) H update, hscheme 0, dt = 0.005:
# rho = 1e12 (noise negligible), 8 replicates, Tmax 1000, alpha = 14.0855 ... 14.0885 in steps of 0.0002.
# The failure times near the fold give the ghost-passage fit t0 + A / sqrt(alpha_f - alpha) (Section 3.4).
# Written 2026-12-17 from the stored logs (the runs of 2026-12-15 were started by hand); a rerun of alpha = 14.0873
# gave byte-identical output.
# usage: ./run_detfold.sh   -> results/detfold/a*.log, a*_rep.csv
cd "$(dirname "$0")"
PD=../../deterministic/continuation/results/beta10/prof
mkdir -p results/detfold
for j in $(seq 0 15); do
    a=$(awk -v j=$j 'BEGIN{printf "%.6f", 14.0855 + 0.0002 * j}')
    read pf pa pc < <(python3 pick_prof.py $PD $a)
    ./spde prof=$pf alpha=$a rho=1e12 nrep=8 Tmax=1000 out=results/detfold/a$a > results/detfold/a$a.log 2>&1 &
done
wait
echo done
