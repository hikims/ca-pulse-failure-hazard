#!/bin/bash
# (1) noise-free fold of the SPDE discretisation to 1e-5 (parallel grid), (2) rho = 1e5, 3e5 band scans, 192 reps, T = 1000.
cd "$(dirname "$0")"; PD=../../deterministic/continuation/results/beta10/prof; mkdir -p results/high results/high/det
f=$PD/prof_c1.2870.txt
for a in $(seq 14.08700 0.00005 14.08800); do ( r=$(./spde prof=$f alpha=$a rho=1e30 nrep=1 Tmax=3000 out=results/high/det/a$a | grep -o "failures=[0-9]"); echo "$a $r" ) & done > results/high/det_grid.txt; wait
sort -g results/high/det_grid.txt > results/high/det_grid_sorted.txt
AS=$(awk '$2=="failures=0"{print $1; exit}' results/high/det_grid_sorted.txt)
echo "alpha*_sim (first surviving) = $AS"
band(){ case $1 in 100000) echo "-0.0005 0.0045";; 300000) echo "-0.0005 0.0025";; esac; }
for rho in 100000 300000; do
  read lo hi < <(band $rho)
  for j in $(seq 0 11); do
    a=$(awk -v s=$AS -v l=$lo -v h=$hi -v j=$j 'BEGIN{printf "%.6f", s+l+(h-l)*j/11}')
    read pf pa pc < <(python3 pick_prof.py $PD $a)
    ./spde prof=$pf alpha=$a rho=$rho nrep=192 Tmax=1000 out=results/high/a${a}_rho${rho} | sed "s/^/prof_c=$pc /"
  done
done
echo done
