#!/bin/bash
# AMS at the validation points (beta 10), where direct simulations measured the failure rate.
# Levels from the pilot runs (results/pilot): CA = median peak height, CS = CA - one sd.
# usage: ./run_valid.sh <binary> <runs> <seed> <outdir> [seq]   (seq: one point at a time, all threads)
BIN=${1:-./ams}
RUNS=${2:-4}
SEED=${3:-21}
OUT=${4:-results/valid}
SEQ=${5:-}
mkdir -p $OUT
PROF=../../deterministic/continuation/results/beta10/prof
#   rho     alpha       CA     CS
for job in "100000 14.08885 1.557 1.532" "100000 14.08935 1.569 1.545" "30000 14.093776 1.609 1.576" \
           "10000 14.098850 1.636 1.581" "10000 14.101930 1.655 1.605" \
           "1000 14.149615 1.830 1.710" "1000 14.163170 1.867 1.747"; do
    set -- $job
    prof=$(python3 ../../stochastic/spde/pick_prof.py $PROF $2 | cut -d' ' -f1)
    $BIN prof=$prof alpha=$2 beta=10 rho=$1 CA=$3 CS=$4 CB=0.3 N=100 k=1 runs=$RUNS burn=100 \
        seed=$SEED out=$OUT/a$2_rho$1 > $OUT/a$2_rho$1.log 2>&1 &
    if [ -n "$SEQ" ]; then
        wait
    fi
done
wait
