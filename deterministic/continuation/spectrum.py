"""Leading eigenvalues of the co-moving linearisation dumped by newton (jac=FILE): shift-invert Arnoldi at several shifts."""
import sys, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
def load(f):
    h=open(f).readline(); n=int(h.split('n=')[1].split()[0])
    d=np.loadtxt(f,skiprows=1); N=3*n
    return sp.csc_matrix((d[:,2],(d[:,0].astype(int),d[:,1].astype(int))),shape=(N,N)), h.strip()
def leading(A, shifts=(0.02,0.3,1.0,2.0,3.0,4.5,6.0,8.0,11.0), k=8):
    ev=[]
    for s in shifts:
        try: w=sla.eigs(A,k=k,sigma=s,return_eigenvectors=False,tol=1e-10,maxiter=1500); ev.extend(w)
        except Exception as e: print("  shift",s,"failed:",e)
    ev=np.array(ev); ev=ev[np.argsort(-ev.real)]
    out=[]
    for z in ev:
        if not any(abs(z-u)<1e-6*max(1,abs(z)) for u in out): out.append(z)
    return np.array(out)
if __name__=='__main__':
    for f in sys.argv[1:]:
        A,h=load(f); ev=leading(A)
        print(h); print("  leading:", "  ".join(f"{z.real:+.5f}{z.imag:+.4f}i" for z in ev[:8]))
