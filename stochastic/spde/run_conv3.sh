#!/bin/bash
# MATCOM revision runs of 2026-12-17 evening, two queues next to the conv2 queue (run_conv2.sh):
#   queue B: epsH = 1500 blind test (blind_eps1500_jobs.txt, predictions frozen in records/BLIND_EPS1500_PREDICTIONS.txt)
#            followed by the far point rho = 1e3 at dt 0.005 and 0.00125 (blind_far_jobs.txt holds both)
#   queue C: dt = 0.00125 at the two near-fold points (conv3_jobs.txt; fold 14.081450 from foldgen_b10dt2)
# A batch ends with its slowest survivor, so most threads idle at the end of each batch; two extra queues use them.
cd "$(dirname "$0")"
./run_batch.sh blind_far_jobs.txt > results/results_blind_far.log 2>&1 &
./run_batch.sh conv3_jobs.txt > results/results_conv3.log 2>&1 &
wait
