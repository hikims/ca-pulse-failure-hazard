#!/bin/bash
# rate convergence at two near-fold beta = 10 points (rho = 1e5, mu = 0.001455; rho = 1e4, mu = 0.008367; predicted
# hazard 1.5e-3 each) under four configurations, each with its own fine-grid fold (run_foldgen.sh):
#   base (dt 0.005, dx 0.05, L 300), dt (dt 0.0025), dx (dx 0.025), L (L 600).  seed 3, nrep 192, Tmax 1500, hscheme 1.
# jobs from conv_jobs.txt: NAME PROFDIR ALPHA RHO [extra]   -> results/conv_NAME/
cd "$(dirname "$0")"
while read NAME PD a rho EXTRA; do
    OUT=results/conv_$NAME
    mkdir -p $OUT
    read pf pa pc < <(python3 pick_prof.py $PD $a 1.245)
    ./spde prof=$pf alpha=$a beta=10 rho=$rho nrep=192 Tmax=1500 seed=3 hscheme=1 $EXTRA out=$OUT/a${a}_rho${rho} \
        | sed "s/^/conv=$NAME prof_c=$pc /"
done < conv_jobs.txt
echo done
