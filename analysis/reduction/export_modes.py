"""export what the OU Monte Carlo needs at one stable profile: CSR of A, sigma^2 on H, e0,f0 (translation), e1 (slow mode),
arrival-weighted f1~ (xi_a = 3), and the reduction numbers."""
import sys, numpy as np, scipy.sparse.linalg as sla, scipy.sparse as sp
from reduction import *
tag=sys.argv[1]; xa=3.0
c,a,dx,U=load_prof(f'prof/prof_c{tag}.txt'); A=load_jac(f'jac_c{tag}.txt').tocsr(); n=len(U); p=dict(P); p['alpha']=a
cs,As,kap=fold_params(); q=c-cs
C,Pp,H=U[:,0],U[:,1],U[:,2]; aH,bH=rates(C,Pp,H,p); sig2=aH*(1-H)+bH*H
Up=np.gradient(U,dx,axis=0); Up[0]=0; Up[-1]=0; Upv=Up.reshape(-1)
Fa=np.zeros_like(U); Fa[:,0]=Pp/(p['kP']+Pp)*C**2/(p['kA']**2+C**2)*H; Fav=Fa.reshape(-1)
wr,vr=sla.eigs(A.tocsc(),k=8,sigma=0.02,tol=1e-12,maxiter=20000); wl,vl=sla.eigs(A.T.tocsc(),k=8,sigma=0.02,tol=1e-12,maxiter=20000)
M=sp.bmat([[A,sp.csc_matrix(Upv[:,None])],[sp.csc_matrix(Upv[None,:]),None]]).tocsc()
Uc=sla.spsolve(M,np.concatenate([-Upv-Fav*2*kap*q,[0.0]]))[:-1]
ov=[abs(np.vdot(vr[:,k],Upv))/np.linalg.norm(vr[:,k])/np.linalg.norm(Upv) for k in range(8)]; k0=int(np.argmax(ov))
ovc=[abs(np.vdot(vr[:,k],Uc))/np.linalg.norm(vr[:,k])/np.linalg.norm(Uc) if k!=k0 else -1 for k in range(8)]; k1=int(np.argmax(ovc))
e0=np.real(vr[:,k0]); e1=np.real(vr[:,k1]); lam1=wr[k1].real
f0=np.real(vl[:,int(np.argmin(abs(wl-wr[k0])))]); f1=np.real(vl[:,int(np.argmin(abs(wl-wr[k1])))])
f0/= f0@e0; f1/= f1@e1
im=int(np.argmax(C)); xi=(np.arange(n)-im)*dx; wgt=np.repeat(np.exp(lam1*np.clip(xi-xa,0,None)/c),3)
f1t=f1*wgt
norm=f1t@Uc; g=(f1t@Fav)/norm
S=np.sum((f1t.reshape(n,3)[:,2])**2*sig2)/dx/norm**2
print(f"c={c} alpha={a} lam1={lam1:.5f} g={g:.5f} S={S:.4f} norm={norm:.4g} f1t.e1={f1t@e1:.4g} f0.e1={f0@e1:.2e} f1.e0={f1@e0:.2e}")
np.savez(f'modes_c{tag}.npz',e0=e0,e1=e1,f0=f0,f1t=f1t,Uc=Uc,sig2=sig2,U=U,dx=dx,c=c,alpha=a,g=g,S=S,norm=norm,lam1=lam1,kappa=kap,im=im)
# binary for C++: n, dx, nnz, indptr, indices, data, sig2, e0, f0, e1, f1t
with open(f'ou_input_c{tag}.bin','wb') as o:
    np.array([n],np.int64).tofile(o); np.array([dx],np.float64).tofile(o); np.array([A.nnz],np.int64).tofile(o)
    A.indptr.astype(np.int64).tofile(o); A.indices.astype(np.int64).tofile(o); A.data.astype(np.float64).tofile(o)
    for v in (sig2,e0,f0,e1,f1t): np.asarray(v,np.float64).tofile(o)
