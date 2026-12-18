"""theory (normal-form Kramers) vs SPDE rates. Uses fine (rho 1e3-3e4) and high (1e5, 3e5) scans.
Theory: r = (g sqrt(kappa mu_e)/pi) exp(-K rho mu_e^{3/2}), mu_e = alpha - alpha*_sim - delta/rho, K = 8g/(3 S sqrt(kappa))."""
import numpy as np, glob, re, sys
from scipy.optimize import least_squares
AS=14.08735; T=1000.0; t0=50.0
g,kap,K_th=float(sys.argv[1]),float(sys.argv[2]),float(sys.argv[3]); delta_th=float(sys.argv[4]) if len(sys.argv)>4 else np.nan
rows=[]
for f in glob.glob('../../stochastic/spde/results/fine/*_rep.csv')+glob.glob('../../stochastic/spde/results/high/a*_rep.csv'):
    a,rho=re.search(r'a([0-9.]+)_rho([0-9]+)_rep',f).groups(); a=float(a); rho=float(rho)
    t=np.genfromtxt(f,delimiter=',',names=True)['tfail']; cens=t<0; tt=np.where(cens,T,t)
    early=((~cens)&(t<t0)).sum(); at=tt>=t0; late=((~cens)&(t>=t0)).sum(); expo=(tt[at]-t0).sum()
    rows.append((rho,a,early,late,late/expo if expo>0 else np.nan))
R=np.array(rows); R=R[np.lexsort((R[:,1],R[:,0]))]
D=R[(R[:,3]>=3)&(R[:,2]<=19)]; rho,al,lr,w=D[:,0],D[:,1],np.log(D[:,4]),np.sqrt(D[:,3])
print(f"points: {len(D)} over rho = {sorted(set(rho.astype(int)))}")
from scipy.special import logsumexp
QL=0.3   # absorbing speed deficit (failure); result is insensitive once QL >> sqrt(mu/kappa)
def ln_rate_1d(mu,rh,K):
    """exact 1-D mean first-passage time of dq = g(mu - kap q^2)dt + sqrt(S/rho) dW, reflecting at +inf, absorbing at -QL."""
    S=8*g/(3*K*np.sqrt(kap)); D=S/(2*rh); q0=np.sqrt(max(mu,0)/kap)
    y=np.linspace(-QL,q0+12*np.sqrt(D/(g*kap*max(q0,1e-3)))+0.2,6000); h=y[1]-y[0]
    V=-g*(mu*y-kap*y**3/3)
    inner=np.logaddexp.accumulate((-V/D)[::-1])[::-1]+np.log(h)                 # ln int_y^inf e^{-V/D}
    m=y<=q0; ln_tau=logsumexp(V[m]/D+inner[m])+np.log(h)-np.log(D)
    return -ln_tau
def pred(K,dl,lnpre=None):
    return np.array([ln_rate_1d(a-AS-dl/r,r,K) for a,r in zip(al,rho)])
def rep(name,p,fun):
    rms=np.sqrt(np.mean(fun**2)); print(f"{name:52s} {p}  rms(ln r)={rms:.3f}")
f=least_squares(lambda p:(pred(p[0],p[1])-lr)*w,[0.2,160],bounds=([0,-1e4],[1e4,1e5])); rep("free K, free delta (Kramers prefactor)",f"K={f.x[0]:.3f} delta={f.x[1]:.1f}",f.fun/w)
f=least_squares(lambda p:(pred(K_th,p[0])-lr)*w,[160],bounds=([-1e4],[1e5])); rep(f"K = K_th = {K_th:.3f}, free delta",f"delta={f.x[0]:.1f}",f.fun/w)
if np.isfinite(delta_th):
    rep(f"K = K_th, delta = delta_th = {delta_th:.1f} (no free parameter)","",pred(K_th,delta_th)-lr)
    f=least_squares(lambda p:(pred(p[0],delta_th)-lr)*w,[0.2],bounds=([0],[1e4])); rep("delta = delta_th, free K",f"K={f.x[0]:.3f}",f.fun/w)
for dfix in (0.0,):
    f=least_squares(lambda p:(pred(p[0],dfix)-lr)*w,[0.5],bounds=([1e-3],[1e4])); rep(f"delta = {dfix} fixed, free K",f"K={f.x[0]:.3f}",f.fun/w)
print("\nper-rho (K_th, best delta above):")
fd=least_squares(lambda p:(pred(K_th,p[0])-lr)*w,[160]).x[0]
for Rr in sorted(set(rho)):
    k=rho==Rr; fr=least_squares(lambda p:(pred(p[0],p[1])[k]-lr[k])*w[k],[0.2,fd],bounds=([0,-1e4],[1e4,1e5])) if k.sum()>=3 else None
    s=f"  rho={Rr:8.0f} n={k.sum()}  resid(K_th)={np.round((pred(K_th,fd)-lr)[k],2)}"
    if fr is not None: s+=f"  own fit K={fr.x[0]:.3f} delta={fr.x[1]:.1f}"
    print(s)
