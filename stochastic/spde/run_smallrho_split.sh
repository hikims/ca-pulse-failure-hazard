#!/bin/bash
# where does the large fold shift at small rho come from? rho = 2e3, noise everywhere (0), pulse only xi<5 (1), ahead only (2).
cd "$(dirname "$0")"; PD=../../deterministic/continuation/results/beta10/prof; mkdir -p results/srsplit; AS=14.08735
for mu in 0.02 0.06 0.08 0.10; do for nm in 0 1 2; do
  a=$(awk -v s=$AS -v m=$mu 'BEGIN{printf "%.6f", s+m}')
  read pf pa pc < <(python3 pick_prof.py $PD $a)
  ./spde prof=$pf alpha=$a rho=2000 nrep=192 Tmax=1000 trace=1 every=0.5 nmode=$nm out=results/srsplit/mu${mu}_rho2000_n$nm | sed "s/^/mu=$mu nmode=$nm /"
done; done
echo done
