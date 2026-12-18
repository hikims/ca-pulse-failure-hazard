#!/bin/bash
# beta = 10 Newton branches with saved profiles for the rate-convergence check: dx = 0.025 (L 300) and L = 600 (dx 0.05).
# Starting profiles: ../../deterministic/pulse_simulation/results/b10prof_<cfg>.txt (made by run_beta10.sh).  -> results/beta10/prof_<cfg>/
cd "$(dirname "$0")"; G2=../../deterministic/pulse_simulation; R=results/beta10
for cfg in "dx=0.025_L=300" "dx=0.05_L=600"; do
  mkdir -p $R/prof_$cfg
  ./newton prof=$G2/results/b10prof_$cfg.txt par=alpha alpha=20 beta=10 S=1 c0=0 c1=0.3 dc=-0.002 save_every=5 outdir=$R/prof_$cfg > $R/branchsave_$cfg.csv 2> $R/branchsave_$cfg.err &
done
wait
echo done
