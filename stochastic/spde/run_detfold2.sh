#!/bin/bash
# deterministic fold of the exponential H update (hscheme=2 = mean of the binomial scheme), then the exact-sampler rescan.
cd "$(dirname "$0")"; PD=../../deterministic/continuation/results/beta10/prof; mkdir -p results/detfold2
for j in $(seq 0 15); do a=$(awk -v j=$j "BEGIN{printf \"%.6f\", 14.0858+0.0002*j}"); read pf pa pc < <(python3 pick_prof.py $PD $a)
  ./spde prof=$pf alpha=$a rho=1e12 nrep=8 Tmax=1000 hscheme=2 out=results/detfold2/a$a > results/detfold2/a$a.log 2>&1 & done; wait
echo detdone; ./run_binscan2.sh
