#!/bin/bash
# Cost of the splitting estimator (MATCOM revision, 2026-12-18): AMS at the deep-tail point rho = 1e4, mu = 0.020
# (alpha 14.1068, beta 10; levels of stochastic/splitting/run_tail.sh), 192 runs on 192 threads of Seo-103, the thread count of the
# timed direct simulations (run_cost.sh), new seed 44. The runs are also new statistics for that point.
# usage (on Seo-103, when the machine is otherwise idle): ./run_cost_ams.sh
cd "$(dirname "$0")"
HERE=$(pwd)
R=$HERE/results
mkdir -p "$R"
cd ../../stochastic/splitting
OUT=results/cost_ams
mkdir -p $OUT
prof=$(python3 ../../stochastic/spde/pick_prof.py ../../deterministic/continuation/results/beta10/prof 14.1068 | cut -d' ' -f1)
echo "# label wall_s user_s sys_s   (Seo-103, $(date "+%Y-%m-%d %H:%M:%S %Z"), load $(cut -d' ' -f1-3 /proc/loadavg))" >> "$R/cost.txt"
/usr/bin/time -f "ams_rho10000_mu0.020_192runs %e %U %S" -a -o "$R/cost.txt" \
    ./ams prof=$prof alpha=14.1068 beta=10 rho=10000 CA=1.682 CS=1.638 CB=0.3 N=100 k=1 runs=192 burn=100 \
    seed=44 out=$OUT/a14.1068_rho10000 > $OUT/a14.1068_rho10000.log 2>&1
