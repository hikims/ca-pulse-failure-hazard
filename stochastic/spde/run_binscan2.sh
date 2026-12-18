#!/bin/bash
# failure-rate scan, binomial channels with the exact sampler (spde.cpp after 2026-12-15 evening).
cd "$(dirname "$0")"; PD=../../deterministic/continuation/results/beta10/prof; mkdir -p results/binscan2; AS=14.08735
band(){ case $1 in 1000) echo "0.03 0.20";; 2000) echo "0.01 0.13";; 4000) echo "0.005 0.08";; 10000) echo "0.0 0.04";; 30000) echo "0.0 0.02";; 100000) echo "0.0 0.0045";; esac; }
for rho in 100000 30000 10000 4000 2000 1000; do
  read lo hi < <(band $rho)
  for j in $(seq 0 9); do
    a=$(awk -v s=$AS -v l=$lo -v h=$hi -v j=$j 'BEGIN{printf "%.6f", s+l+(h-l)*j/9}')
    read pf pa pc < <(python3 pick_prof.py $PD $a)
    ./spde prof=$pf alpha=$a rho=$rho nrep=192 Tmax=1000 hscheme=1 out=results/binscan2/a${a}_rho${rho} | sed "s/^/prof_c=$pc /"
  done
done
echo done
