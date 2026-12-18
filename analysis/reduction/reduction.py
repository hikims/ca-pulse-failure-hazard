"""Fold reduction of the travelling pulse (beta = 10, control alpha) for the SPDE with CLE noise on H.
q = c - c* (branch coordinate). Deterministic: dq/dt = g (mu - kappa q^2), mu = alpha - alpha*.
Noise: dq = ... + sqrt(S/rho) dW,  S = sum_i (f1_H,i)^2 sigma_i^2 / dx / (f1.U_c)^2   (cell noise variance sigma^2 dt/(rho dx)).
f1 = left eigenvector of the slow eigenvalue lambda_1 of the co-moving linearisation A (newton jac dump).
Kramers (cubic potential): r = (g sqrt(kappa mu)/pi) exp(-K rho mu^{3/2}),  K = 8 g / (3 S sqrt(kappa))."""
import os, sys, re, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
P=dict(S=1.0, alpha=20.0, beta=float(os.environ.get('BETA','10')), gamma=4.2, rho=0.024, mu=0.001, lam=0.001, kS=0.25, kC=0.08, kH=0.15,
       epsH=1000.0, gH=30.0, dH=1e4, qoff=0.0, kP=1.0, kR=1.0, kA=0.4, Jin=0.02, rC=300.0)
# another beta: BETA=9 python3 reduction.py 1.0870  reads b9/prof_c*.txt, b9/jac_c*.txt and the beta9 Newton branch
BT=os.environ.get('BETA','10'); RD='.' if BT=='10' else f'b{BT}'
# second model (2026-12-18): MODEL=atri python3 s0_branch.py reads atri/prof, atri/jac_c*.txt and the Newton branch in
# ../../deterministic/continuation/results/atri (single-pool model of Atri et al. 1993, alpha = k_flux mu, H = n)
MODEL=os.environ.get('MODEL','m0')
if MODEL=='atri':
    P=dict(alpha=4.58, bA=0.111, V1=0.889, k1=0.7, k2=0.7, vpump=2.0, kpump=0.1, jleak=0.02, taun=2.0)
    BT='atri'; RD='atri'
def rates(C,Pp,H,p):
    if 'taun' in p:                    # Atri: opening k2^2/(k2^2+C^2)/tau_n, closing C^2/(k2^2+C^2)/tau_n
        C2=C*C; k22=p['k2']**2
        return k22/(k22+C2)/p['taun'], C2/(k22+C2)/p['taun']
    C2=C*C; x=p['gH']*Pp/(p['dH']+Pp); fP=1+x; fPq=1+p['qoff']*x; fC=1+p['rC']*C2/(p['kR']**2+C2); Q=p['kH']**2/(p['kH']**2+C2)
    return fP*fC*Q/p['epsH'], fPq*fC*(1-Q)/p['epsH']
def load_prof(f):
    h=open(f).readline(); c=float(re.search(r'c=([0-9.]+)',h).group(1)); a=float(re.search(r'alpha=([0-9.]+)',h).group(1)); dx=float(re.search(r'dx=([0-9.]+)',h).group(1))
    U=np.loadtxt(f,skiprows=1); return c,a,dx,U
def load_jac(f):
    h=open(f).readline(); n=int(h.split('n=')[1].split()[0]); d=np.loadtxt(f,skiprows=1)
    return sp.csc_matrix((d[:,2],(d[:,0].astype(int),d[:,1].astype(int))),shape=(3*n,3*n))
def fold_params(branch=f'../../deterministic/continuation/results/{"atri" if BT=="atri" else "beta"+BT}/branch_dx=0.05_L=300.csv'):
    d=np.genfromtxt(branch,delimiter=',',names=True); c,a=d['c'],d['alpha']; i=np.argmin(a); j=slice(max(i-15,0),i+16)
    co=np.polyfit(c[j],a[j],2); cs=-co[1]/(2*co[0]); return cs, np.polyval(co,cs), co[0]   # c*, alpha*, kappa
def analyse(tag, out=True):
    c,a,dx,U=load_prof(f'{RD}/prof/prof_c{tag}.txt'); A=load_jac(f'{RD}/jac_c{tag}.txt'); n=len(U); p=dict(P); p['alpha']=a
    cs,As,kap=fold_params(); q=c-cs
    C,Pp,H=U[:,0],U[:,1],U[:,2]
    Up=np.gradient(U,dx,axis=0); Up[0]=0; Up[-1]=0; Upv=Up.reshape(-1)
    Fa=np.zeros_like(U); Fa[:,0]=Pp/(p['kP']+Pp)*C**2/(p['kA']**2+C**2)*H; Fav=Fa.reshape(-1)
    aH,bH=rates(C,Pp,H,p); sig2=aH*(1-H)+bH*H
    # right/left eigenpairs near 0
    sigma=0.02
    wr,vr=sla.eigs(A,k=8,sigma=sigma,tol=1e-12,maxiter=20000); wl,vl=sla.eigs(A.T.tocsc(),k=8,sigma=sigma,tol=1e-12,maxiter=20000)
    ov=[abs(np.vdot(vr[:,k],Upv))/np.linalg.norm(vr[:,k])/np.linalg.norm(Upv) for k in range(len(wr))]
    k0=int(np.argmax(ov))
    # slow pulse mode: localised (large weight where the pulse is), not the far-field modes -0.001/-0.0067
    loc=[]
    im=int(np.argmax(C)); win=np.zeros(n,bool); win[max(0,im-400):min(n,im+200)]=True
    for k in range(len(wr)):
        v=np.abs(vr[:,k].reshape(n,3)); loc.append((v[win]**2).sum()/(v**2).sum())
    # U_c: bordered solve  A v = -U' - F_alpha * dalpha/dc,  <U', v> = 0
    dadc=2*kap*q
    M=sp.bmat([[A,sp.csc_matrix(Upv[:,None])],[sp.csc_matrix(Upv[None,:]),None]]).tocsc()
    rhs=np.concatenate([-Upv-Fav*dadc,[0.0]]); Uc=sla.spsolve(M,rhs)[:-1]
    # slow mode = right eigenvector (other than translation) with the largest overlap with U_c
    ovc=[abs(np.vdot(vr[:,k],Uc))/np.linalg.norm(vr[:,k])/np.linalg.norm(Uc) if k!=k0 else -1 for k in range(len(wr))]
    k1=int(np.argmax(ovc)); lam1=wr[k1].real; kl=int(np.argmin(abs(wl-wr[k1]))); f1=np.real(vl[:,kl])
    loc=[ovc[k1]]*len(wr)
    norm=f1@Uc
    g=(f1@Fav)/norm
    f1H=f1.reshape(n,3)[:,2]
    S_modal=np.sum(f1H**2*sig2)/dx/norm**2          # naive white-noise projection (diverges with the domain ahead)
    # arrival-time weighting: a perturbation created at xi > xi_a acts on q only when it reaches the front xi_a;
    # its late-time effect is f1_H(xi) e^{lambda1 (t-s)}, i.e. a kick f1_H(xi) e^{lambda1 (xi-xi_a)/c} at arrival.
    im=int(np.argmax(C)); xi=(np.arange(n)-im)*dx
    # The last NB cells (Neumann boundary of the Newton domain) carry a spurious, very large adjoint value: drop them,
    # and add the frozen-field tail beyond the domain end analytically (H relaxes with lamH = -(aH+bH) at rest).
    NB=3; keep=np.arange(n)<n-NB
    aR,bR=rates(C[-1:],Pp[-1:],H[-1:],p); lamH=-(aR[0]+bR[0])
    Sarr={}
    for xa in (0.0,1.0,2.0,3.0,5.0):
        wgt=np.repeat(np.exp(lam1*np.clip(xi-xa,0,None)/c),3); ft=f1*wgt; nt=ft@Uc
        h=(ft.reshape(n,3)[:,2]/nt)**2*sig2/dx
        tail=h[n-10]*np.exp(2*lamH*10*dx/c)/(1-np.exp(2*lamH*dx/c))
        Sarr[xa]=h[keep].sum()+tail
    S=Sarr[0.0]
    K=8*g/(3*S*np.sqrt(kap))
    Ks={xa:8*g/(3*v*np.sqrt(kap)) for xa,v in Sarr.items()}
    res=dict(Sarr=Sarr,Ks=Ks,S_modal=S_modal,c=c,alpha=a,q=q,cstar=cs,alphastar=As,kappa=kap,lam1=lam1,lam1_pred=-2*g*kap*q,g=g,S=S,K=K,
             overlap_e0=ov[k0],eigs=np.sort(wr.real)[::-1][:6], loc1=loc[k1])
    if out:
        print(f"c={c:.4f} alpha={a:.5f} q={q:+.4f} | c*={cs:.4f} alpha*={As:.5f} kappa={kap:.4f}")
        print(f"  eigenvalues near 0: {np.round(np.sort(wr.real)[::-1][:6],5)}  translation overlap {ov[k0]:.4f}; slow mode lambda1={lam1:.5f} (overlap with U_c {loc[k1]:.3f})")
        print(f"  g={g:.5f}  check lambda1 = -2 g kappa q = {-2*g*kap*q:.5f}")
        print(f"  naive S={S_modal:.4g};  arrival-weighted S, boundary cells dropped (xi_a=0,1,2,3,5): "+", ".join(f"{v:.4g}" for v in Sarr.values()))
        print(f"  K = 8g/(3 S sqrt(kappa)) for xi_a=0,1,2,3,5: "+", ".join(f"{v:.4g}" for v in Ks.values()))
    return res
if __name__=='__main__':
    for tag in sys.argv[1:]: analyse(tag)
