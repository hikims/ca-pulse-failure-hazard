#!/bin/bash
# Second model: fine fold scan (31 values of alpha, step 4e-5, 2 noise-free trajectories, T = 3000 s) for one time step.
# usage: ./run_atri_fine.sh dt -> results/atri_fine_dt<dt>/
cd "$(dirname "$0")"
DT=$1
OUT=results/atri_fine_dt$DT
mkdir -p $OUT
cat atri_fine_jobs.txt | xargs -P 31 -L 1 bash -c './spde_m2 model=1 prof=$1 alpha=$0 rho=1000000000000 hscheme=2 \
    dt='$DT' nrep=2 Tmax=3000 Cfail=0.25 Tdead=5 seed=1 out='$OUT'/a$0_rho1000000000000 > '$OUT'/a$0.log 2>&1'
echo done
