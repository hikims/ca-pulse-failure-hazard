"""per-rho fit of (K, delta) with the exact 1-D first-passage rate, for a result folder (CLE: fine+high, binomial: binscan)."""
import numpy as np, glob, re, sys
g,kap=0.73,2.0234
src=open('compare.py').read(); exec(src[src.index('from scipy.special'):src.index('def pred')])
AS=14.08735; T=1000.0; t0=50.0
def load(globs):
    rows=[]
    for f in sum([glob.glob(x) for x in globs],[]):
        a,rho=re.search(r'a([0-9.]+)_rho([0-9]+)_rep',f).groups(); a=float(a); rho=float(rho)
        t=np.genfromtxt(f,delimiter=',',names=True)['tfail']; cens=t<0; tt=np.where(cens,T,t)
        early=((~cens)&(t<t0)).sum(); at=tt>=t0; late=((~cens)&(t>=t0)).sum(); expo=(tt[at]-t0).sum()
        rows.append((rho,a,early,late,late/expo if expo>0 else np.nan))
    R=np.array(rows); return R[(R[:,3]>=3)&(R[:,2]<=19)]
sets={'CLE (reflected)':['../../stochastic/spde/results/fine/*_rep.csv','../../stochastic/spde/results/high/a*_rep.csv'],'binomial (std lib)':['../../stochastic/spde/results/binscan/*_rep.csv'],'binomial exact':['../../stochastic/spde/results/binscan2/*_rep.csv']}
Ks=np.linspace(0.1,1.0,37); ds=np.arange(-150,251,5.0)
for name,gl in sets.items():
    D=load(gl); print(f"== {name}: {len(D)} rare-event points")
    for R_ in sorted(set(D[:,0])):
        k=D[:,0]==R_; al,lr=D[k,1],np.log(D[k,4])
        pr=lambda K,d: np.array([ln_rate_1d(x-AS-d/R_,R_,K) for x in al])
        if k.sum()>=3:
            Z=np.array([[np.sqrt(np.mean((pr(K,d)-lr)**2)) for d in ds] for K in Ks]); i,j=np.unravel_index(np.argmin(Z),Z.shape)
            free=f"free: K={Ks[i]:.3f} delta={ds[j]:.0f} rms={Z[i,j]:.2f}"
        else: free="free: n/a"
        z=[np.sqrt(np.mean((pr(0.34,d)-lr)**2)) for d in ds]; j=int(np.argmin(z))
        print(f"  rho={R_:8.0f} n={k.sum():2d}  K=0.34 fixed: delta={ds[j]:.0f} rms={z[j]:.2f}   {free}")
