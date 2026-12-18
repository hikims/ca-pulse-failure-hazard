#!/bin/bash
# deterministic fold vs time step: hscheme 0 (Euler H) and 2 (exponential H), dt = 0.005 (coarse check), 0.0025, 0.00125; rho=1e12, 2 reps.
cd "$(dirname "$0")"; PD=../../deterministic/continuation/results/beta10/prof; mkdir -p results/dtfold
for dt in 0.0025 0.00125; do for hs in 0 2; do
 for j in $(seq 0 25); do a=$(awk -v j=$j "BEGIN{printf \"%.6f\", 14.0800+0.0004*j}"); read pf pa pc < <(python3 pick_prof.py $PD $a)
  ./spde prof=$pf alpha=$a rho=1e12 nrep=2 Tmax=1000 dt=$dt hscheme=$hs out=results/dtfold/a${a}_dt${dt}_hs$hs > results/dtfold/a${a}_dt${dt}_hs$hs.log 2>&1 &
 done; done; done; wait; echo done
