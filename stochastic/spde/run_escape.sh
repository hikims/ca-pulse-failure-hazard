#!/bin/bash
# Escape-path diagnostic (MATCOM revision, 2026-12-17): beta 10, the two near-fold points of Table 4 and a far
# point at rho = 1e3, mu = 0.0487 (predicted rate 8.8e-4); 192 trajectories each, Tmax 1500, failure check and trace
# every 0.25 time units (trace=2: leading edge, trailing edge, peak C per check), seeds 801-803, hscheme 1.
# Binary: spde_trace = spde.cpp with the trace=2 option (identical failure times to spde for trace 0/2, checked).
# -> results/escape/a<alpha>_rho<rho>_rep.csv and _x.bin
cd "$(dirname "$0")"
OUT=results/escape
mkdir -p $OUT
PD=../../deterministic/continuation/results/beta10/prof
for job in "14.088258 100000 801" "14.095170 10000 802" "14.135542 1000 803"; do
    set -- $job
    read pf pa pc < <(python3 pick_prof.py $PD $1 1.245)
    ./spde_trace prof=$pf alpha=$1 beta=10 rho=$2 nrep=192 Tmax=1500 seed=$3 hscheme=1 every=0.25 trace=2 \
        out=$OUT/a$1_rho$2 | sed "s/^/escape prof_c=$pc /"
done
echo done
