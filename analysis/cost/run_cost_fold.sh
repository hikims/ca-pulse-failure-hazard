#!/bin/bash
# Cost of locating the simulator's own fold at beta = 10 (step 2 of Algorithm 2 of the paper), one row of the cost
# table (Table 3 of the paper; run 2026-12-17). Same protocol as stochastic/spde/run_foldgen.sh with the noise-free
# exponential update only (hscheme 2): 25 values of alpha around the guess (step 5e-5), nrep 2, Tmax 3000, all 25 runs
# in parallel. /usr/bin/time times the whole batch (wall, and user + system CPU of all runs). Output below analysis/cost/.
# usage (on Seo-103): nohup ./run_cost_fold.sh > results/run_cost_fold.out 2>&1 &
cd "$(dirname "$0")"
HERE=$(pwd)
R=$HERE/results
mkdir -p "$R/fold"
echo "# label wall_s user_s sys_s   (Seo-103, $(nproc) cores, $(date "+%Y-%m-%d %H:%M:%S %Z"))" >> "$R/cost.txt"
cd "$HERE/../../stochastic/spde"
batch() {
    for j in $(seq 0 24); do
        a=$(awk -v s=14.0868 -v j=$j 'BEGIN{printf "%.6f", s - 0.0006 + 0.00005 * j}')
        read pf pa pc < <(python3 pick_prof.py ../../deterministic/continuation/results/beta10/prof "$a" 1.245)
        ./spde prof="$pf" alpha="$a" beta=10 rho=1e9 nrep=2 Tmax=3000 hscheme=2 out="$R/fold/hs2_a$a" \
            > "$R/fold/hs2_a$a.log" 2>&1 &
    done
    wait
}
export -f batch
export R
/usr/bin/time -f "fold_location_hs2 %e %U %S" -a -o "$R/cost.txt" bash -c batch
echo done
