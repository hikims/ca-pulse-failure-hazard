import numpy as np, sys
sys.argv=['x','0.734','2.0234','0.200']
exec(open('compare.py').read().split('f=least_squares')[0])
k=rho>=3e4
def r_(K,d): return np.sqrt(np.mean((pred(K,d)[k]-lr[k])**2))
Ks=np.linspace(0.15,0.6,46); ds=np.linspace(-40,60,26)
Z=np.array([[r_(K,d) for d in ds] for K in Ks]); i,j=np.unravel_index(np.argmin(Z),Z.shape)
print(f"rho>=3e4 ({k.sum()} pts): best K={Ks[i]:.3f} delta={ds[j]:.0f} rms={Z[i,j]:.3f}")
zz=[r_(K,0.8) for K in Ks]; a=int(np.argmin(zz)); print(f"delta=0.8 (theory): best K={Ks[a]:.3f} rms={zz[a]:.3f}")
print(f"K=0.200 (theory), delta=0.8: rms={r_(0.2,0.8):.3f}")
# 1-sigma-like range of K: rms within +10 %
ok=[K for K,z in zip(Ks,zz) if z<=1.1*zz[a]]; print(f"K range with rms <= 1.1 x min: {min(ok):.3f}-{max(ok):.3f}")
r=pred(Ks[a],0.8)-lr
for R_ in sorted(set(rho[k])): kk=rho==R_; print(f"  rho={R_:8.0f} resid={np.round(r[kk],2)}")
