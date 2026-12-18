#!/bin/bash
# AMS in the deep tail (beta 10; alpha = simulator fold 14.08680 + mu), where direct simulation is too slow.
# Levels from the pilot runs (results/pilot_tail): CA = median peak height, CS = CA - one sd.
# All points run concurrently; each run is one thread.
# usage: ./run_tail.sh <binary> <runs> <seed> <outdir>
BIN=${1:-./ams}
RUNS=${2:-32}
SEED=${3:-41}
OUT=${4:-results/tail}
mkdir -p $OUT
PROF=../../deterministic/continuation/results/beta10/prof
#   rho     alpha    CA     CS
for job in "100000 14.0908 1.583 1.563" "100000 14.0918 1.592 1.571" "100000 14.0928 1.604 1.585" \
           "10000 14.1068 1.682 1.638" "10000 14.1108 1.703 1.659" "10000 14.1148 1.716 1.674" \
           "1000 14.1868 1.930 1.823" "1000 14.2068 1.978 1.873"; do
    set -- $job
    prof=$(python3 ../../stochastic/spde/pick_prof.py $PROF $2 | cut -d' ' -f1)
    $BIN prof=$prof alpha=$2 beta=10 rho=$1 CA=$3 CS=$4 CB=0.3 N=100 k=1 runs=$RUNS burn=100 \
        seed=$SEED out=$OUT/a$2_rho$1 > $OUT/a$2_rho$1.log 2>&1 &
done
wait
