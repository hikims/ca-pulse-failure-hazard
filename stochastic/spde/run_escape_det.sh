#!/bin/bash
# Noise-free reference for the escape-path diagnostic (MATCOM revision, 2026-12-17): the speed of the simulator's own
# pulse at the alpha values of run_escape.sh (dt = 0.005) and at the same distance from the dt = 0.0025 fold
# (dt = 0.0025), hscheme 2 (mean channel update), rho = 1e12, two trajectories, Tmax 400, trace every 0.25.
# escape_paths.py subtracts (noise-free speed - Newton c_s) from the simulated speeds.
# -> results/escape_det/a<alpha>_dt<dt>_rep.csv and _x.bin
cd "$(dirname "$0")"
OUT=results/escape_det
mkdir -p $OUT
PD=../../deterministic/continuation/results/beta10/prof
for job in "14.088258 0.005" "14.095170 0.005" "14.135542 0.005" "14.084692 0.0025" "14.091604 0.0025" \
    "14.131978 0.0025"; do
    set -- $job
    read pf pa pc < <(python3 pick_prof.py $PD $1 1.245)
    ./spde_trace prof=$pf alpha=$1 beta=10 rho=1e12 nrep=2 Tmax=400 seed=1 hscheme=2 every=0.25 trace=2 dt=$2 \
        out=$OUT/a$1_dt$2 > $OUT/a$1_dt$2.log 2>&1 &
done
wait
echo done
