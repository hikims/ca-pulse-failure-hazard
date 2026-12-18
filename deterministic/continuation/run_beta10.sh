#!/bin/bash
# beta = 10, control alpha: (1) grid/domain convergence of the fold, (2) spectra along both branches,
# (3) direct simulation from the unstable pulse (bisection of the amplitude perturbation, escape times).
cd "$(dirname "$0")"; G2=../../deterministic/pulse_simulation; R=results/beta10; mkdir -p $R/prof $R/jac $R/sim
PY=~/venvs/sci/bin/python
# (1) starting profiles from the simulator at alpha = 20
for cfg in "dx=0.05 L=300" "dx=0.025 L=300" "dx=0.0125 L=300" "dx=0.05 L=600"; do
  set -- $cfg; tag="${1}_${2}"
  ( cd $G2 && if [ "$2" = "L=600" ]; then K=L; V=600; else K=dx; V=${1#dx=}; fi; ./pulse key2=$K v2=$V beta=10 alpha=20 $1 $2 Trun=400 Tmeas=150 dump=1 2>/dev/null > results/b10_$tag.txt ) &
done; wait
# the simulator names the dump after key2 (dx): rename to the config tag
( cd $G2/results && mv profile_dx0.05_0.txt "b10prof_dx=0.05_L=300.txt" && mv profile_dx0.025_0.txt "b10prof_dx=0.025_L=300.txt" && mv profile_dx0.0125_0.txt "b10prof_dx=0.0125_L=300.txt" && mv profile_L600_0.txt "b10prof_dx=0.05_L=600.txt" )
for cfg in "dx=0.05_L=300" "dx=0.025_L=300" "dx=0.0125_L=300" "dx=0.05_L=600"; do
  if [ "$cfg" = "dx=0.05_L=300" ]; then extra="save_every=5 outdir=$R/prof"; else extra=""; fi
  ./newton prof=$G2/results/b10prof_$cfg.txt par=alpha alpha=20 beta=10 S=1 c0=0 c1=0.3 dc=-0.002 $extra > $R/branch_$cfg.csv 2> $R/branch_$cfg.err &
done; wait
echo "branches done"
# (2) spectra on ~24 profiles along the branch
ls $R/prof/prof_c*.txt | awk 'NR%12==1' > $R/speclist.txt
cat $R/speclist.txt | xargs -P 48 -I{} bash -c 'f={}; b=$(basename $f .txt); ./newton prof=$f par=alpha beta=10 S=1 jac='$R'/jac/$b.jac 2>/dev/null && '$PY' spectrum.py '$R'/jac/$b.jac > '$R'/jac/$b.spec 2>&1; rm -f '$R'/jac/$b.jac'
echo "spectra done"
# (3) unstable pulse: the saved profile whose alpha is closest to 15 on the slow branch
read UF UA < <($PY - <<'PY'
import glob,re
best=None
for f in glob.glob('results/beta10/prof/prof_c*.txt'):
    h=open(f).readline(); c=float(re.search(r'c=([0-9.]+)',h).group(1)); a=float(re.search(r'alpha=([0-9.]+)',h).group(1))
    if c<1.0 and (best is None or abs(a-15)<abs(best[1]-15)): best=(f,a)
print(best[0],best[1])
PY
)
echo "unstable profile $UF alpha=$UA" | tee $R/sim/which.txt
esc(){ $G2/pulse init=$UF alpha=$UA beta=10 pert=$1 trace=1 Trun=200 Tmeas=20 2>/dev/null | awk -v a0=$2 '/TRACE/{split($4,q,"="); split($3,t,"="); if(q[2]>1.3*a0){print "up",t[2]; exit} if(q[2]<0.7*a0){print "down",t[2]; exit}}'; }
A0=$(awk 'NR>1{if($1>m)m=$1}END{print m}' $UF)
for p in -0.05 0 0.05; do echo "pert=$p $(esc $p $A0)"; done | tee $R/sim/coarse.txt
lo=-0.05; hi=0.05
for round in 1 2 3 4 5 6; do
  for j in $(seq 1 16); do p=$(awk -v a=$lo -v b=$hi -v j=$j 'BEGIN{printf "%.14f",a+(b-a)*j/17}'); echo "$p $(esc $p $A0 | awk '{print $1}')" & done > $R/sim/ms_$round.txt; wait
  read lo hi < <(sort -g $R/sim/ms_$round.txt | awk -v L=$lo -v H=$hi '{p[NR]=$1; r[NR]=$2} END{a=L; b=H; for(i=1;i<=NR;i++){ if(r[i]=="up"){b=p[i]; break} a=p[i] } print a, b}')
  echo "round $round: [$lo, $hi]"
done
echo "edge $lo $hi" | tee $R/sim/edge.txt
pe=$(awk -v a=$lo -v b=$hi 'BEGIN{printf "%.12f",(a+b)/2}')
for d in 1e-2 1e-3 1e-4 1e-5 1e-6 1e-7; do for sg in 1 -1; do p=$(awk -v e=$pe -v s=$sg -v d=$d 'BEGIN{printf "%.12f",e+s*d}'); echo "$sg $d $(esc $p $A0)" & done; done | sort -k1,1n -k2,2g > $R/sim/escape.txt; wait
# final states for +/- 1e-3 (speed, amplitude)
for sg in 1 -1; do p=$(awk -v e=$pe -v s=$sg 'BEGIN{printf "%.12f",e+s*1e-3}'); $G2/pulse init=$UF alpha=$UA beta=10 pert=$p Trun=300 Tmeas=100 2>/dev/null | tail -1; done > $R/sim/final.txt
echo done
