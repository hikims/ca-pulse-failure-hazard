import numpy as np, sys
sys.argv=['x','0.734','2.0234','0.200']
exec(open('compare.py').read().split('f=least_squares')[0])
def rms(K,d): return np.sqrt(np.mean(((pred(K,d)-lr))**2))
Ks=np.exp(np.linspace(np.log(0.05),np.log(5),41)); ds=np.linspace(-50,400,46)
Z=np.array([[rms(K,d) for d in ds] for K in Ks]); i,j=np.unravel_index(np.argmin(Z),Z.shape)
print(f"best: K={Ks[i]:.3f} delta={ds[j]:.0f} rms={Z[i,j]:.3f}")
for K in (0.2,):
    k=np.argmin(abs(Ks-K)); print(f"K=0.2 best delta={ds[np.argmin(Z[k])]:.0f} rms={Z[k].min():.3f}")
for d in (0.8,):
    zz=[rms(K,d) for K in Ks]; print(f"delta=0.8 best K={Ks[int(np.argmin(zz))]:.3f} rms={min(zz):.3f}")
K,d=Ks[i],ds[j]; r=pred(K,d)-lr
for R_ in sorted(set(rho)): k=rho==R_; print(f"  rho={R_:8.0f} resid={np.round(r[k],2)}")
# per-rho best K at fixed best delta, and free (K,delta) per rho with >=3 points
for R_ in sorted(set(rho)):
    k=rho==R_
    if k.sum()<3: continue
    Zr=np.array([[np.sqrt(np.mean((pred(K_,d_)[k]-lr[k])**2)) for d_ in ds] for K_ in Ks]); a,b=np.unravel_index(np.argmin(Zr),Zr.shape)
    print(f"  rho={R_:8.0f}: own best K={Ks[a]:.3f} delta={ds[b]:.0f} rms={Zr[a,b]:.3f}")
