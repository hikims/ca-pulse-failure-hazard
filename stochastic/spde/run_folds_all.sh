#!/bin/bash
# The calls behind the simulator's own folds (the calls were typed by hand on 2026-12-15/16; this file was written
# 2026-12-17 from the alpha ranges of the stored output):
#   run_beta_fold.sh   coarse fold scan at beta = 9 and 12           -> results/detfold_b9, detfold_b12
#   run_foldcheck.sh   fine fold scan at beta = 9, 10, 12              -> results/foldcheck_b*
#   run_foldgen.sh     beta = 10 with dt halved, dx halved, L doubled, and beta = 11  -> results/foldgen_*
# Reruns of beta = 11 at alpha = 15.3692 and of the dt case at alpha = 14.08324 (hscheme 2) gave byte-identical
# output.  The grid (dx, L) is taken from the profile file; only dt needs an extra argument.
# Fold fits: python3 ../../analysis/reduction/foldgen.py NAME g kappa.
cd "$(dirname "$0")"
P10=../../deterministic/continuation/results/beta10
./run_beta_fold.sh 9 1.2137 12.78927
./run_beta_fold.sh 12 1.3004 16.63385
./run_foldcheck.sh 9 1.2137 12.79553
./run_foldcheck.sh 10 1.245 14.0868
./run_foldcheck.sh 12 1.3004 16.64373
./run_foldgen.sh b10dt $P10/prof 1.245 14.08324 10 dt=0.0025
./run_foldgen.sh b10dx "$P10/prof_dx=0.025_L=300" 1.245 14.08664 10
./run_foldgen.sh b10L "$P10/prof_dx=0.05_L=600" 1.245 14.0868 10
./run_foldgen.sh b11 ../../deterministic/continuation/results/beta11/prof 1.2737 15.3692 11
