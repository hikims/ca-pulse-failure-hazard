#!/bin/bash
# Space-time data for the kymograph figure (MATCOM manuscript, Fig. 3), beta = 10, rho = 1e4, alpha = 14.095170
# (the convergence-base point, mu = 0.00837 from the simulator's own fold 14.08680).
#   (1) the first 24 replicates of seed 901 with snapshots of C every time unit, every 4th cell (snap.bin);
#       seed 901 was already run to t = 1500 by analysis/cost, so the failure times are known in advance and the
#       rep.csv written here must agree with analysis/cost/results/spde/a14.095170_rho10000_rep.csv;
#   (2) one noise-free run of the same scheme (hscheme 2 = mean of the binomial update) with snapshots,
#       which gives the reference speed of the co-moving frame;
#   (3) extract_kymo.py keeps the replicates listed below as small .npz files.
# usage (on Seo-103): ./run_kymo.sh > results/run_kymo.out 2>&1
cd "$(dirname "$0")"
HERE=$(pwd)
R=$HERE/results
mkdir -p "$R"
PY=~/venvs/sci/bin/python
ALPHA=14.095170
cd "$HERE/../../stochastic/spde"
read pf pa pc < <(python3 pick_prof.py ../../deterministic/continuation/results/beta10/prof $ALPHA 1.245)
echo "profile $pf (alpha $pa, c $pc)"
./spde prof="$pf" alpha=$ALPHA beta=10 rho=10000 nrep=24 Tmax=1000 seed=901 hscheme=1 \
    snap=24 snapdt=1 snapstride=4 out="$R/noisy"
./spde prof="$pf" alpha=$ALPHA beta=10 rho=10000 nrep=1 Tmax=600 seed=901 hscheme=2 \
    snap=1 snapdt=1 snapstride=4 out="$R/det"
cd "$HERE"
$PY extract_kymo.py "$R/noisy_snap.bin" "$R/noisy" 0 7 11 13 21
$PY extract_kymo.py "$R/det_snap.bin" "$R/det" 0
echo done
