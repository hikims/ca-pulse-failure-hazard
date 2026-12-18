#!/bin/bash
# More AMS runs at the two rho = 1e3 deep-tail points of run_tail.sh, whose 32 runs (seed 41) gave a heavy-tailed
# run distribution (sd of log10 p 0.5-0.7; the three largest runs carry 40-60 % of the mean). 96 more runs each,
# new seed, same levels and N; pooled with results/tail in the analysis. Waits for the stochastic/spde convergence batches.
while pgrep -f "run_batch.sh" > /dev/null; do
    sleep 60
done
date
OUT=results/tail_more
mkdir -p $OUT
PROF=../../deterministic/continuation/results/beta10/prof
#   rho     alpha    CA     CS
for job in "1000 14.1868 1.930 1.823" "1000 14.2068 1.978 1.873"; do
    set -- $job
    prof=$(python3 ../../stochastic/spde/pick_prof.py $PROF $2 | cut -d' ' -f1)
    nice -n 10 ./ams prof=$prof alpha=$2 beta=10 rho=$1 CA=$3 CS=$4 CB=0.3 N=100 k=1 runs=96 burn=100 \
        seed=43 out=$OUT/a$2_rho$1 > $OUT/a$2_rho$1.log 2>&1 &
done
wait
date
