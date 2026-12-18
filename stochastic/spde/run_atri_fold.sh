#!/bin/bash
# Second model (Atri et al. 1993, model=1): fold of the simulator from noise-free runs (exponential channel update,
# hscheme=2, the mean of the binomial update), 2 trajectories per alpha, T = 1000 s, failure = peak C below 0.25 for 5 s.
# usage: ./run_atri_fold.sh [dt]   (default 0.005) -> results/atri_fold_dt<dt>/
cd "$(dirname "$0")"
DT=${1:-0.005}
OUT=results/atri_fold_dt$DT
mkdir -p $OUT
cat atri_fold_jobs.txt | xargs -P 48 -L 1 bash -c './spde_m2 model=1 prof=$1 alpha=$0 rho=1000000000000 hscheme=2 \
    dt='$DT' nrep=2 Tmax=1000 Cfail=0.25 Tdead=5 seed=1 out='$OUT'/a$0_rho1000000000000 > '$OUT'/a$0.log 2>&1'
echo done
