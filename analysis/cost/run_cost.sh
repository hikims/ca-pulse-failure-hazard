#!/bin/bash
# Computational cost of the two routes to a failure rate at beta = 10 (Table 5 of the MATCOM manuscript).
#   Direct route: one SPDE ensemble point (192 trajectories, Tmax 1500, binomial channels, hscheme 1), at the
#                 convergence-base settings for rho = 1e5 and rho = 1e4, new seed 901.
#   Predictor:    (a) Newton continuation of the whole beta = 10 pulse branch, saving every 5th profile;
#                 (b) Jacobians at the 23 profiles used for g and S_eff;
#                 (c) the g / S_eff sweep along the branch (s0_branch.py, on the stored Jacobians).
#                 The hazard itself (milliseconds per point) is timed on the desktop computer.
# /usr/bin/time gives wall time and CPU time (user + system).  Everything is written below analysis/cost/ only.
# usage (on Seo-103): nohup ./run_cost.sh > results/run_cost.out 2>&1 &
cd "$(dirname "$0")"
HERE=$(pwd)
R=$HERE/results
mkdir -p "$R/spde" "$R/prof" "$R/jac" "$HERE/work"
PY=~/venvs/sci/bin/python

timed() {
    # timed LABEL COMMAND...   -> appends "LABEL wall user sys" (seconds) to results/cost.txt
    local label=$1
    shift
    /usr/bin/time -f "$label %e %U %S" -a -o "$R/cost.txt" "$@"
}

echo "# label wall_s user_s sys_s   (Seo-103, $(nproc) cores, $(date "+%Y-%m-%d %H:%M:%S %Z"))" >> "$R/cost.txt"

# 1. direct route: SPDE ensemble points
cd "$HERE/../../stochastic/spde"
for point in "14.088258 100000" "14.095170 10000"; do
    set -- $point
    alpha=$1
    rho=$2
    read pf pa pc < <(python3 pick_prof.py ../../deterministic/continuation/results/beta10/prof "$alpha" 1.245)
    timed "spde_rho$rho" ./spde prof="$pf" alpha="$alpha" beta=10 rho="$rho" nrep=192 Tmax=1500 seed=901 \
        hscheme=1 out="$R/spde/a${alpha}_rho${rho}" > "$R/spde_rho$rho.out"
done

# 2a. predictor: Newton continuation of the branch
cd "$HERE/../../deterministic/continuation"
timed "newton_branch" ./newton prof=../../deterministic/pulse_simulation/results/b10prof_dx=0.05_L=300.txt par=alpha alpha=20 beta=10 \
    S=1 c0=0 c1=0.3 dc=-0.002 save_every=5 outdir="$R/prof" > "$R/branch.csv" 2> "$R/branch.err"

# 2b. predictor: Jacobians at the profiles used by s0_branch.py (all in one timed shell)
tags=$(cd ../../analysis/reduction && ls jac_c*.txt | sed 's/^jac_c//; s/\.txt$//')
export R
timed "jacobians_x$(echo $tags | wc -w)" bash -c '
    for t in '"$(echo $tags)"'; do
        ./newton prof=../../analysis/reduction/prof/prof_c$t.txt par=alpha beta=10 S=1 jac=$R/jac/jac_c$t.txt 2>/dev/null
    done'

# 2c. predictor: g and S_eff along the branch, in a work folder next to analysis/reduction (same relative paths)
cd "$HERE/work"
cp ../../../analysis/reduction/s0_branch.py ../../../analysis/reduction/reduction.py .
ln -sfn ../../../analysis/reduction/prof prof
for f in ../../../analysis/reduction/jac_c*.txt; do ln -sf "$f" .; done
ln -sfn ../../deterministic/continuation "$HERE/deterministic/continuation"    # so that ../../deterministic/continuation seen from work/ is deterministic/continuation
BETA=10 timed "s0_branch" $PY s0_branch.py > "$R/s0_branch.out" 2>&1
cmp s0branch_b10.txt ../../../analysis/reduction/s0branch_b10.txt && echo "s0_branch output identical to the stored table" >> "$R/cost.txt"
echo done >> "$R/cost.txt"
