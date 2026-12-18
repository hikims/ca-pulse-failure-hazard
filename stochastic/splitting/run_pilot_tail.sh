#!/bin/bash
# pilot runs at the deep-tail points (beta 10; alpha = simulator fold 14.08680 + mu), to choose CA and CS.
# usage: ./run_pilot_tail.sh <binary>
BIN=${1:-./ams}
OUT=results/pilot_tail
mkdir -p $OUT
PROF=../../deterministic/continuation/results/beta10/prof
for job in "100000 14.0908" "100000 14.0918" "100000 14.0928" "10000 14.1068" "10000 14.1108" "10000 14.1148" \
           "1000 14.1868" "1000 14.2068"; do
    set -- $job
    prof=$(python3 ../../stochastic/spde/pick_prof.py $PROF $2 | cut -d' ' -f1)
    $BIN prof=$prof alpha=$2 beta=10 rho=$1 pilot=1 runs=4 Tpilot=1000 burn=100 CA=3 CS=2 seed=12 \
        out=$OUT/a$2_rho$1 > $OUT/a$2_rho$1.log 2>&1 &
done
wait
