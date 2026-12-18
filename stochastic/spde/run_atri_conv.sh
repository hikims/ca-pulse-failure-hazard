#!/bin/bash
# Second model: time-step check after the ensembles of run_atri.sh (POST HOC). Two points (rho 2e3, mu 0.00799 and
# rho 1e4, mu 0.00242), each at dt = 0.005 (alpha_sim 4.542082) and dt = 0.0025 (alpha_sim 4.542151, same mu), seeds
# 2 and 3, 192 replicates, Tmax = 1500 s. Jobs: rho alpha profile dt seed (atri_conv_jobs.txt).
cd "$(dirname "$0")"
OUT=results/atri_conv
mkdir -p $OUT
cat atri_conv_jobs.txt | xargs -P 8 -L 1 bash -c './spde_m2 model=1 prof=$2 alpha=$1 rho=$0 hscheme=1 dt=$3 \
    nrep=192 Tmax=1500 Cfail=0.25 Tdead=5 seed=$4 out='$OUT'/a$1_rho$0_dt$3_s$4 > '$OUT'/a$1_rho$0_dt$3_s$4.log 2>&1'
echo done
