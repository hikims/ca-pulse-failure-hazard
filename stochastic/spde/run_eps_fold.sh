#!/bin/bash
# Second blind test (gating time scale epsH = 1500 instead of 1000, beta 10): coarse scan of the simulator's own fold,
# hscheme 2 (mean update of H), rho 1e12, 2 trajectories, Tmax 1000, alpha = 13.6048 ... 13.6268 (Newton fold 13.60683).
# The fine scan follows with run_foldgen.sh (guess from this scan).  -> results/epsfold_coarse/
cd "$(dirname "$0")"
PD=../../deterministic/continuation/results/eps1500/prof
OUT=results/epsfold_coarse
mkdir -p $OUT
for j in $(seq 0 22); do
    a=$(awk -v j=$j 'BEGIN{printf "%.6f", 13.6048 + 0.001 * j}')
    read pf pa pc < <(python3 pick_prof.py $PD $a 1.1193)
    ./spde prof=$pf alpha=$a beta=10 epsH=1500 rho=1e12 nrep=2 Tmax=1000 hscheme=2 out=$OUT/a$a > $OUT/a$a.log 2>&1 &
done
wait
echo done
