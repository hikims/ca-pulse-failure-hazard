#!/bin/bash
# fine-grid own fold of the simulator for one configuration (as run_foldcheck.sh, generalised):
# hscheme=2 (mean update) and hscheme=1 (binomial, rho = 1e9), alpha = guess -0.0006 ... +0.0006 step 0.00005, Tmax 3000.
# usage: ./run_foldgen.sh NAME PROFDIR CSTAR GUESS BETA [extra spde args, e.g. dt=0.0025]   -> results/foldgen_NAME/
cd "$(dirname "$0")"
NAME=$1; PD=$2; CS=$3; AF=$4; B=$5; shift 5; EXTRA="$@"
OUT=results/foldgen_$NAME
mkdir -p $OUT
for hs in 2 1; do
    for j in $(seq 0 24); do
        a=$(awk -v s=$AF -v j=$j 'BEGIN{printf "%.6f", s - 0.0006 + 0.00005 * j}')
        read pf pa pc < <(python3 pick_prof.py $PD $a $CS)
        ./spde prof=$pf alpha=$a beta=$B rho=1e9 nrep=2 Tmax=3000 hscheme=$hs $EXTRA out=$OUT/hs${hs}_a$a > $OUT/hs${hs}_a$a.log 2>&1 &
    done
done
wait
echo done $NAME
