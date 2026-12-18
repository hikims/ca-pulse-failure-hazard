#!/bin/bash
# pilot runs: peak-height statistics of the quasi-stationary pulse at the validation points (beta 10),
# used to choose CA (A-set) and CS (Sigma) for the AMS runs. usage: ./run_pilot.sh <binary>
BIN=${1:-./ams}
PROF=../../deterministic/continuation/results/beta10/prof
for job in "100000 14.08885" "100000 14.08935" "30000 14.093776" "10000 14.098850" "10000 14.101930" \
           "1000 14.149615" "1000 14.163170"; do
    set -- $job
    rho=$1
    alpha=$2
    prof=$(python3 ../../stochastic/spde/pick_prof.py $PROF $alpha | cut -d' ' -f1)
    $BIN prof=$prof alpha=$alpha beta=10 rho=$rho pilot=1 runs=4 Tpilot=1000 burn=100 \
        CA=1.6 CS=1.55 seed=11 out=results/pilot/a${alpha}_rho${rho} &
done
wait
