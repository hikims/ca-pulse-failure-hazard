#!/bin/bash
# speed fluctuations with binomial channels (hscheme=1); same jobs as run_varq.sh plus rho=1e5.
cd "$(dirname "$0")"; PD=../../deterministic/continuation/results/beta10/prof; mkdir -p results/varqbin; AS=14.08735
for job in "1e6 0.0015" "1e6 0.0035" "1e6 0.0075" "1e6 0.015" "1e6 0.03" "3e5 0.0035" "3e5 0.0075" "3e5 0.015" "3e5 0.03" "1e5 0.0075" "1e5 0.015" "1e5 0.03"; do
  read rho mu <<< "$job"; a=$(awk -v s=$AS -v m=$mu 'BEGIN{printf "%.6f", s+m}')
  read pf pa pc < <(python3 pick_prof.py $PD $a)
  ./spde prof=$pf alpha=$a rho=$rho nrep=192 Tmax=1000 hscheme=1 trace=1 every=0.5 out=results/varqbin/mu${mu}_rho${rho} | sed "s/^/mu=$mu prof_c=$pc /"
done
echo done
