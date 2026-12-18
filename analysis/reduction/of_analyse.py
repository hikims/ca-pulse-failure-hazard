import numpy as np, sys
from scipy.optimize import curve_fit
tau=0.5; burn=float(sys.argv[1]) if len(sys.argv)>1 else 200; mmax=80
m=np.load('modes_c1.2670.npz'); g=0.73; lam1=abs(float(m['lam1']))
for v in ('all','pulse','ahead'):
    d=np.fromfile(f'ofo_{v}.bin'); nr,mm=np.frombuffer(d[:2].tobytes(),np.int64); X=d[2:].reshape(nr,mm)
    V=np.diff(X[:,int(burn/tau):],axis=1)/tau; dv=V-V.mean(axis=1,keepdims=True)
    cov=np.array([np.mean(dv[:,:dv.shape[1]-k]*dv[:,k:]) for k in range(mmax+1)])
    fn=lambda k,A,gm: A*np.exp(-gm*tau*k)*2*(np.cosh(gm*tau)-1)/(gm*tau)**2
    (A,gm),_=curve_fit(fn,np.arange(1,mmax+1),cov[1:],p0=[cov[1],lam1])
    print(f"{v:6s}: Var q (rho=1) = {A:8.3f}  gamma = {gm:.4f} (|lam1| {lam1:.4f})  S_lin = 2 gamma Var q = {2*gm*A:.3f}   lag0 {cov[0]:.2f}  mean speed dev {V.mean():+.2e}")
