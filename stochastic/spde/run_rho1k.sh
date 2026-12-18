#!/bin/bash
# extra rho = 1e3 failure-rate points at beta = 9, 10, 12 (binomial channels, exact sampler, dt = 0.005),
# seed = 2, Tmax = 1500.  jobs from rho1k_jobs.txt (analysis/reduction/rho1k_plan.py) -> results/rho1k_b$B
cd "$(dirname "$0")"
while read B CS rho a mu rp; do
    PD=../../deterministic/continuation/results/beta$B/prof
    OUT=results/rho1k_b$B
    mkdir -p $OUT
    read pf pa pc < <(python3 pick_prof.py $PD $a $CS)
    ./spde prof=$pf alpha=$a beta=$B rho=$rho nrep=192 Tmax=1500 seed=2 hscheme=1 out=$OUT/a${a}_rho${rho} \
        | sed "s/^/beta=$B mu=$mu rpred=$rp prof_c=$pc /"
done < rho1k_jobs.txt
echo done
