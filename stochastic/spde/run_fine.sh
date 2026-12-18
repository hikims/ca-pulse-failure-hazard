#!/bin/bash
# fine scan inside the late-failure band for each rho: 12 alpha values, 192 replicates (TBB), T = 1000.
# Initial condition = stable-branch Newton profile with the nearest alpha (alpha* = 14.0875 in this discretisation).
cd "$(dirname "$0")"; PD=../../deterministic/continuation/results/beta10/prof; mkdir -p results/fine
AS=14.0875
band(){ case $1 in 1000) echo "0.10 0.26";; 2000) echo "0.05 0.16";; 4000) echo "0.02 0.10";; 10000) echo "0.003 0.05";; 30000) echo "0.0 0.03";; esac; }
for rho in 1000 2000 4000 10000 30000; do
  read lo hi < <(band $rho)
  for j in $(seq 0 11); do
    a=$(awk -v s=$AS -v l=$lo -v h=$hi -v j=$j 'BEGIN{printf "%.5f", s+l+(h-l)*j/11}')
    read f pa pc < <(python3 pick_prof.py $PD $a)
    ./spde prof=$f alpha=$a rho=$rho nrep=192 Tmax=1000 out=results/fine/a${a}_rho${rho} | sed "s/^/prof_c=$pc /"
  done
done
echo done
