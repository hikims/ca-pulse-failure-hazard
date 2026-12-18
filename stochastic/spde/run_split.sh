#!/bin/bash
# split the SPDE noise: nmode=1 pulse only (xi < 5), nmode=2 ahead only (xi >= 5); rho = 1e6.
cd "$(dirname "$0")"; PD=../../deterministic/continuation/results/beta10/prof; mkdir -p results/split; AS=14.08735
for job in "0.0035 1" "0.0035 2" "0.0075 1" "0.0075 2"; do
  read mu nm <<< "$job"; a=$(awk -v s=$AS -v m=$mu 'BEGIN{printf "%.6f", s+m}')
  read pf pa pc < <(python3 pick_prof.py $PD $a)
  ./spde prof=$pf alpha=$a rho=1e6 nrep=192 Tmax=1000 trace=1 every=0.5 nmode=$nm out=results/split/mu${mu}_rho1e6_n$nm | sed "s/^/mu=$mu nmode=$nm /"
done
echo done
