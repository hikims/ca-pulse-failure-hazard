#!/bin/bash
# Delta-t convergence campaign of the failure rate (MATCOM revision, 2026-12-17 night): beta 10, the two near-fold
# points of Table 4 (rho 1e5, mu 0.001455; rho 1e4, mu 0.008367), each configuration at its own fold.
#   step 1: fine fold of the simulator at dt = 0.00125 (run_foldgen.sh, guess 14.08144 from the coarse dtfold scan)
#   step 2: base (dt 0.005) and dt 0.0025 batches up to 20 per point (conv2_jobs.txt, seeds 106-138 and 206-238)
# dt = 0.00125 batches follow in conv3_jobs.txt once its fold is fitted (analysis/reduction/fold_fits.py).
cd "$(dirname "$0")"
./run_foldgen.sh b10dt2 ../../deterministic/continuation/results/beta10/prof 1.245 14.08144 10 dt=0.00125 > results/foldgen_b10dt2.out 2>&1 &
./run_batch.sh conv2_jobs.txt > results/results_conv2.log 2>&1
wait
echo all done >> results/results_conv2.log
