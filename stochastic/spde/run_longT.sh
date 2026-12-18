#!/bin/bash
# overnight 2026-12-15: (1) dt check of failure rates, rho=1e4, dt=0.0025, alpha = own fold 14.08324 + mu;
# (2) rare-event scan, T = 6000, alpha chosen for predicted rates 3e-4, 5e-5, 1.5e-5, 5e-6 (K=0.36, fold 14.08680).
# Both with binomial channels (hscheme=1, exact sampler).
cd "$(dirname "$0")"; PD=../../deterministic/continuation/results/beta10/prof; mkdir -p results/dtrate results/longT
for mu in 0.00702 0.00965 0.01205 0.01399 0.01594; do
  a=$(awk -v m=$mu 'BEGIN{printf "%.6f", 14.08324+m}'); read pf pa pc < <(python3 pick_prof.py $PD $a)
  ./spde prof=$pf alpha=$a rho=10000 nrep=192 Tmax=1000 dt=0.0025 hscheme=1 out=results/dtrate/a${a}_rho10000 | sed "s/^/dt=0.0025 mu=$mu /"
done
for job in "1000 14.149615" "1000 14.163170" "1000 14.171522" "1000 14.178757" "4000 14.110079" "4000 14.115617" "4000 14.118992" "4000 14.121897" "10000 14.098850" "10000 14.101930" "10000 14.103794" "10000 14.105394" "30000 14.092247" "30000 14.093776" "30000 14.094692" "30000 14.095475" ; do
  read rho a <<< "$job"; read pf pa pc < <(python3 pick_prof.py $PD $a)
  ./spde prof=$pf alpha=$a rho=$rho nrep=192 Tmax=6000 hscheme=1 out=results/longT/a${a}_rho${rho} | sed "s/^/T=6000 /"
done
echo done
