#!/bin/bash
# spectra along the beta=10 alpha branch, one BLAS thread per process
cd "$(dirname "$0")"; R=results/beta10; PY=~/venvs/sci/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
rm -rf $R/jac2; mkdir -p $R/jac2
ls $R/prof/prof_c*.txt | awk 'NR%12==1' > $R/speclist.txt
cat $R/speclist.txt | xargs -P 32 -I{} bash -c 'f={}; b=$(basename $f .txt); ./newton prof=$f par=alpha beta=10 S=1 jac='$R'/jac2/$b.jac 2>/dev/null && '$PY' spectrum.py '$R'/jac2/$b.jac > '$R'/jac2/$b.spec 2>&1; rm -f '$R'/jac2/$b.jac'
echo done
