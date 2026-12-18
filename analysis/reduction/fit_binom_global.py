"""usage: fit_binom_global.py [folder] [alpha_ref]. global fit of the binomial scan: (a) K free, delta=0.8 (theory); (b) K free + common alpha offset dA (reference alpha* error); (c) all-theory K=0.345, delta=0.8."""
import numpy as np
import sys
exec(open('fit_per_rho.py').read().split("sets=")[0])
DIR=sys.argv[1] if len(sys.argv)>1 else 'binscan'; AS=float(sys.argv[2]) if len(sys.argv)>2 else AS; print('folder',DIR,'reference alpha*',AS)
D=load([f'../../stochastic/spde/results/{DIR}/*_rep.csv']); lr=np.log(D[:,4])
def pr(K,d,dA): return np.array([ln_rate_1d(a-AS-dA-d/r,r,K) for r,a in D[:,:2]])
rms=lambda p: np.sqrt(np.mean((p-lr)**2))
Ks=np.linspace(0.2,0.6,41)
z=[rms(pr(K,0.8,0)) for K in Ks]; i=int(np.argmin(z)); print(f"(a) delta=0.8: K={Ks[i]:.3f} rms={z[i]:.3f}  (K range rms<min+0.05: {Ks[np.array(z)<z[i]+0.05].min():.2f}-{Ks[np.array(z)<z[i]+0.05].max():.2f})")
dAs=np.linspace(-0.0015,0.0015,31)
Z=np.array([[rms(pr(K,0.8,dA)) for dA in dAs] for K in Ks]); i,j=np.unravel_index(np.argmin(Z),Z.shape)
print(f"(b) K={Ks[i]:.3f} dA={dAs[j]:+.4f} rms={Z[i,j]:.3f}")
print(f"(c) all-theory K=0.345 delta=0.8: rms={rms(pr(0.345,0.8,0)):.3f}")
p=pr(0.345,0.8,0)
for (r,a,_,_,rt),q in zip(D,p): print(f"  rho={r:8.0f} a={a:.4f} rate={rt:.3e} theory={np.exp(q):.3e} ratio={rt/np.exp(q):.2f}")
