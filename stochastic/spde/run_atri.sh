#!/bin/bash
# Second model (Atri et al. 1993, model=1): noisy ensembles at the 20 design points of
# analysis/reduction/atri_predict.py (predictions fixed beforehand in records/ATRI_PREDICTIONS.txt).
# Binomial channels (hscheme=1), dt = 0.005, 192 replicates, Tmax = 1500 s, seed 1,
# failure = peak C below 0.25 for 5 s. Jobs: rho alpha profile (atri_jobs.txt).
cd "$(dirname "$0")"
OUT=results/atri
mkdir -p $OUT
cat atri_jobs.txt | xargs -P 20 -L 1 bash -c './spde_m2 model=1 prof=$2 alpha=$1 rho=$0 hscheme=1 dt=0.005 \
    nrep=192 Tmax=1500 Cfail=0.25 Tdead=5 seed=1 out='$OUT'/a$1_rho$0 > '$OUT'/a$1_rho$0.log 2>&1'
echo done
