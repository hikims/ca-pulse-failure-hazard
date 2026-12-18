"""print the stable-branch profile (c > c*) whose alpha is closest to the target: path alpha c
usage: pick_prof.py profdir alpha [cstar]   (cstar default 1.245 = beta 10)"""
import sys, glob, re
d=sys.argv[1]; at=float(sys.argv[2]); cs=float(sys.argv[3]) if len(sys.argv)>3 else 1.245; best=None
for f in glob.glob(d+'/prof_c*.txt'):
    h=open(f).readline(); c=float(re.search(r'c=([0-9.]+)',h).group(1)); a=float(re.search(r'alpha=([0-9.]+)',h).group(1))
    if c>cs and (best is None or abs(a-at)<abs(best[1]-at)): best=(f,a,c)
print(best[0], best[1], best[2])
