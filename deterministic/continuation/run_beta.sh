#!/bin/bash
# fold of the travelling pulse at another beta (control alpha), dx = 0.05, L = 300, as run_beta10.sh step (1):
# simulated profile at alpha = 20, then the alpha branch with profiles saved every 5 steps.
# usage: ./run_beta.sh 9      -> results/beta9/{prof, branch_dx=0.05_L=300.csv}
# Rerun check 2026-12-17 (Seo-103, beta = 9): the branch file was identical byte for byte to the stored one;
# the saved profiles differed from the stored ones by at most 3e-12.
cd "$(dirname "$0")"
B=$1
G2=../../deterministic/pulse_simulation
R=results/beta$B
mkdir -p $R/prof
( cd $G2 && ./pulse key2=beta v2=$B alpha=20 dx=0.05 L=300 Trun=400 Tmeas=150 dump=1 2>/dev/null > results/b${B}_dx=0.05_L=300.txt )
mv $G2/results/profile_beta${B}_0.txt $G2/results/b${B}prof_dx=0.05_L=300.txt
./newton prof=$G2/results/b${B}prof_dx=0.05_L=300.txt par=alpha alpha=20 beta=$B S=1 c0=0 c1=0.3 dc=-0.002 \
    save_every=5 outdir=$R/prof > $R/branch_dx=0.05_L=300.csv 2> $R/branch_dx=0.05_L=300.err
echo done
