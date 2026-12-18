#!/bin/bash
# Fine snapshots of the failure of replicate 13 (seed 901) for the pulse-life image (2026-12-17 evening):
# same run as run_kymo.sh (beta = 10, rho = 1e4, alpha = 14.095170, hscheme 1, same binary and seed, so the same
# trajectory; snapshots draw no random numbers), but C every 0.1 time units and every 4th cell.  The first 14
# replicates are stored (replicate 13 is the 14th); only frames of replicate 13 with t >= 760 are kept
# (results/fine_rep13.npz).  The recorded failure time of replicate 13 must again be 833.
# usage (on Seo-103): ./run_kymo_fine.sh > results/run_kymo_fine.out 2>&1
cd "$(dirname "$0")"
HERE=$(pwd)
R=$HERE/results
PY=~/venvs/sci/bin/python
ALPHA=14.095170
cd "$HERE/../../stochastic/spde"
read pf pa pc < <(python3 pick_prof.py ../../deterministic/continuation/results/beta10/prof $ALPHA 1.245)
echo "profile $pf (alpha $pa, c $pc)"
./spde prof="$pf" alpha=$ALPHA beta=10 rho=10000 nrep=14 Tmax=845 seed=901 hscheme=1 \
    snap=14 snapdt=0.1 snapstride=4 out="$R/fine"
cd "$HERE"
$PY - "$R/fine_snap.bin" "$R/fine_rep13.npz" <<'PYEOF'
import sys
import numpy as np
from extract_kymo import read_snapshots
d = read_snapshots(sys.argv[1])[13]
keep = d["t"] >= 760
np.savez_compressed(sys.argv[2], t=d["t"][keep], shift=d["shift"][keep], C=d["C"][keep], im0=d["im0"],
                    dx_out=d["dx_out"], dx=d["dx"])
print(f"rep 13: {keep.sum()} frames kept, t {d['t'][keep][0]:.1f}-{d['t'][-1]:.1f}")
PYEOF
sed -n 15p "$R/fine_rep.csv"
rm -f "$R/fine_snap.bin"
echo done
