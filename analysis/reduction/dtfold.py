"""deterministic fold of the simulator vs dt (results/dtfold): fit failure time t0 + A/sqrt(af - alpha), A = pi/(g sqrt kap) fixed and free."""
import numpy as np, glob, re
from scipy.optimize import curve_fit
A0=np.pi/(0.73*np.sqrt(2.0234))
D={}
for f in glob.glob('../../stochastic/spde/results/dtfold/*.log'):
    a,dt,hs=re.search(r'a([0-9.]+)_dt([0-9.]+)_hs(\d)',f).groups(); s=open(f).read()
    m=re.search(r'failures=(\d+) exposure=([0-9.]+)',s)
    if m: D.setdefault((float(dt),int(hs)),[]).append((float(a),int(m.group(1)),float(m.group(2))))
print("prior: dt=0.005 hs0 af=14.08734, hs2 af=14.08680 (fine grid)")
for k in sorted(D):
    R=np.array(sorted(D[k])); fail=R[R[:,1]==2]; ok=R[R[:,1]==0]
    a,t=fail[:,0],fail[:,2]/2; sel=a>=a.max()-0.004
    p,_=curve_fit(lambda x,t0,af: t0+A0/np.sqrt(np.clip(af-x,1e-9,None)),a[sel],t[sel],p0=[-13,a.max()+1e-4])
    try: q,_=curve_fit(lambda x,t0,af,B: t0+B/np.sqrt(np.clip(af-x,1e-9,None)),a[sel],t[sel],p0=[-13,a.max()+1e-4,3]); fr=f"free af={q[1]:.5f} A={q[2]:.3f}"
    except Exception as e: fr="free fit failed"
    print(f"dt={k[0]:<8} hs={k[1]}  last fail {a.max():.4f} first survive {ok[:,0].min() if len(ok) else np.nan:.4f}  A fixed af={p[1]:.5f}  {fr}")
