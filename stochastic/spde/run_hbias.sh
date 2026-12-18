#!/bin/bash
# deterministic fold of the SPDE discretisation when the rest H is lowered by dH (constant extra drift -(a+b) dH on H).
cd "$(dirname "$0")"; PD=../../deterministic/continuation/results/beta10/prof; mkdir -p results/hbias; f=$PD/prof_c1.2870.txt
LS=0.0066659   # a+b at rest
for dH in 0 0.0005 0.001 0.002 0.004; do
  d=$(awk -v l=$LS -v h=$dH 'BEGIN{printf "%.4e", -l*h}')
  for a in $(seq 14.080 0.002 14.240); do ( r=$(./spde prof=$f alpha=$a rho=1e30 nrep=1 Tmax=1500 Hdrift=$d out=results/hbias/tmp_${dH}_$a | grep -o "failures=[0-9]"); echo "$dH $a $r" ) & done; wait
done > results/hbias/grid.txt
echo done
