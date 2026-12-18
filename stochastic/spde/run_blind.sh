#!/bin/bash
# beta = 11 blind test (predictions in records/BLIND_B11_PREDICTIONS.txt), seed 4, Tmax 1500 (binomial channels, exact sampler, dt = 0.005).
# jobs from blind_b11_jobs.txt (analysis/reduction/beta_plan.py): beta cstar rho alpha mu predicted_rate
cd "$(dirname "$0")"
while read B CS rho a mu rp; do
    PD=../../deterministic/continuation/results/beta$B/prof
    OUT=results/blind_b$B
    mkdir -p $OUT
    read pf pa pc < <(python3 pick_prof.py $PD $a $CS)
    ./spde prof=$pf alpha=$a beta=$B rho=$rho nrep=192 Tmax=1500 seed=4 hscheme=1 out=$OUT/a${a}_rho${rho} \
        | sed "s/^/beta=$B mu=$mu rpred=$rp prof_c=$pc /"
done < blind_b11_jobs.txt
echo done
