"""fine scan: hazard after the transient, constancy of the hazard, and the scaling of ln r with rho and the distance to an effective fold."""
import numpy as np, glob, re
from scipy.optimize import least_squares
AS=14.0875; T=1000.0; t0=50.0
rows=[]
for f in glob.glob('results/fine/*_rep.csv'):
    a,rho=re.search(r'a([0-9.]+)_rho([0-9]+)_rep',f).groups(); a=float(a); rho=float(rho)
    t=np.genfromtxt(f,delimiter=',',names=True)['tfail']; cens=t<0; tt=np.where(cens,T,t)
    early=((~cens)&(t<t0)).sum(); at=tt>=t0                           # at risk after t0
    late=((~cens)&(t>=t0)).sum(); expo=(tt[at]-t0).sum()
    r=late/expo if expo>0 else np.nan
    # hazard in two halves of [t0,T]
    tm=0.5*(t0+T); e1=(np.minimum(tt[at],tm)-t0).sum(); n1=((~cens)&(t>=t0)&(t<tm)).sum()
    e2=np.clip(tt[at]-tm,0,None).sum(); n2=((~cens)&(t>=tm)).sum()
    rows.append(dict(rho=rho,alpha=a,mu=a-AS,early=early,late=late,expo=expo,r=r,n1=n1,r1=n1/e1 if e1>0 else np.nan,n2=n2,r2=n2/e2 if e2>0 else np.nan))
rows.sort(key=lambda d:(d['rho'],d['alpha']))
with open('results/fine_summary.csv','w') as o:
    o.write('rho,alpha,mu,early_lt50,late,exposure_after50,rate,n_first_half,rate_first_half,n_second_half,rate_second_half\n')
    for d in rows: o.write(f"{d['rho']:.0f},{d['alpha']:.5f},{d['mu']:.5f},{d['early']},{d['late']},{d['expo']:.0f},{d['r']:.4e},{d['n1']},{d['r1']:.4e},{d['n2']},{d['r2']:.4e}\n")
for d in rows: print(f"rho={d['rho']:6.0f} mu={d['mu']:.4f} early={d['early']:3d} late={d['late']:3d} r={d['r']:.2e}  halves {d['n1']}/{d['n2']}: {d['r1']:.2e} {d['r2']:.2e}")
# rare-event data: no early failures, >=3 late failures
D=[d for d in rows if d['early']==0 and d['late']>=3]
print(f"\nrare-event points used: {len(D)}")
rho=np.array([d['rho'] for d in D]); al=np.array([d['alpha'] for d in D]); lr=np.log([d['r'] for d in D]); w=np.sqrt([d['late'] for d in D])
def model(p,rho,al,P):
    lnr0,K,dl=p; mu=np.clip(al-(AS+dl/rho),1e-9,None); return lnr0-K*rho*mu**P
res={}
for P in (1.0,1.25,1.5,1.75,2.0):
    f=least_squares(lambda p:(model(p,rho,al,P)-lr)*w,[0,1,100],bounds=([-20,0,-1e4],[20,1e5,1e5]))
    rms=np.sqrt(np.mean((model(f.x,rho,al,P)-lr)**2)); res[P]=(f.x,rms); print(f"P={P}: lnr0={f.x[0]:.2f} K={f.x[1]:.3g} delta={f.x[2]:.1f} (fold shift delta/rho)  rms={rms:.3f}")
fP=least_squares(lambda p:(p[0]-p[1]*rho*np.clip(al-(AS+p[2]/rho),1e-9,None)**p[3]-lr)*w,[0,1,100,1.5],bounds=([-20,0,-1e4,0.5],[20,1e6,1e5,3]))
print("free exponent: lnr0=%.2f K=%.3g delta=%.1f P=%.3f"%tuple(fP.x))

print("\n=== rare-event fit with rows: late >= 3 and early failures <= 10 % ===")
D=[d for d in rows if d['late']>=3 and d['early']<=19]
rho=np.array([d['rho'] for d in D]); al=np.array([d['alpha'] for d in D]); lr=np.log([d['r'] for d in D]); w=np.sqrt([d['late'] for d in D])
for d in D: print(f"  rho={d['rho']:6.0f} mu={d['mu']:.4f} r={d['r']:.2e} (late {d['late']}, early {d['early']})")
def fit(P=None):
    if P is None:
        g=lambda p:(p[0]-p[1]*rho*np.clip(al-(AS+p[2]/rho),1e-9,None)**p[3]-lr)*w; x0=[0,10,100,1.5]; lb=[-30,0,-1e4,0.5]; ub=[30,1e7,1e5,3]
    else:
        g=lambda p:(p[0]-p[1]*rho*np.clip(al-(AS+p[2]/rho),1e-9,None)**P-lr)*w; x0=[0,10,100]; lb=[-30,0,-1e4]; ub=[30,1e7,1e5]
    f=least_squares(g,x0,bounds=(lb,ub)); return f
for P in (1.0,1.25,1.5,1.75,2.0):
    f=fit(P); rms=np.sqrt(np.mean((f.fun/w)**2)); print(f"P={P}: lnr0={f.x[0]:.2f} K={f.x[1]:.4g} delta={f.x[2]:.1f}  rms(ln r)={rms:.3f}")
f=fit(); rms=np.sqrt(np.mean((f.fun/w)**2)); print("free P: lnr0=%.2f K=%.4g delta=%.1f P=%.3f"%tuple(f.x), f" rms={rms:.3f}")
# bootstrap-free profile of P: rms as a function of P on a grid
print("rms vs P:", "  ".join(f"{P:.2f}:{np.sqrt(np.mean((fit(P).fun/w)**2)):.3f}" for P in np.arange(0.75,2.51,0.25)))
# without fold shift (delta = 0)
g0=lambda p:(p[0]-p[1]*rho*np.clip(al-AS,1e-9,None)**p[2]-lr)*w
f0=least_squares(g0,[0,10,1.5],bounds=([-30,0,0.3],[30,1e7,4])); print("no shift: lnr0=%.2f K=%.4g P=%.3f"%tuple(f0.x), f" rms={np.sqrt(np.mean((f0.fun/w)**2)):.3f}")
# per-rho local slope d ln r / d mu
print("per-rho slope d ln r / d mu:")
for R in sorted(set(rho)):
    k=rho==R
    if k.sum()>=2: s=np.polyfit(al[k],lr[k],1)[0]; print(f"  rho={R:6.0f}: {s:8.1f}   slope/rho^(2/3)={s/R**(2/3):.2f}  slope/rho^(1/2)={s/R**0.5:.2f}")
