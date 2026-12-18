#!/bin/bash
# generic replicate batches with explicit seeds and one output folder per (name, seed), so nothing is overwritten.
# jobs file lines: NAME PROFDIR CSTAR ALPHA RHO BETA SEED [extra spde args]
#   -> results/NAME_s$SEED/a${ALPHA}_rho${RHO}_rep.csv   (nrep 192, Tmax 1500, hscheme 1)
# usage: ./run_batch.sh jobs.txt
cd "$(dirname "$0")"
while read NAME PD CS a rho B SEED EXTRA; do
    [ -z "$NAME" ] && continue
    OUT=results/${NAME}_s$SEED
    mkdir -p $OUT
    read pf pa pc < <(python3 pick_prof.py $PD $a $CS)
    ./spde prof=$pf alpha=$a beta=$B rho=$rho nrep=192 Tmax=1500 seed=$SEED hscheme=1 $EXTRA out=$OUT/a${a}_rho${rho} \
        | sed "s/^/batch=$NAME seed=$SEED prof_c=$pc /"
done < $1
echo done
