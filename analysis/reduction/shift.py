"""noise-induced fold shift from the mean quadratic forcing: Q_k = sum_{i<=j} F_k,ij Cov_ij (same node; i<j counted once with
the full mixed derivative, i==j with 1/2). delta (alpha units x rho): mu_eff = mu - delta/rho with delta = -(f1~.Q)/(norm g)."""
import sys, numpy as np
from reduction import P, rates
m=np.load('modes_c1.2670.npz'); U=m['U']; n=len(U); dx=float(m['dx']); im=int(m['im']); p=dict(P); p['alpha']=float(m['alpha'])
d=np.fromfile(sys.argv[1] if len(sys.argv)>1 else 'ou_cov_c1.2670.bin'); cov=d[1:].reshape(n,6)   # CC CP CH PP PH HH (rho = 1)
def F(C,Pp,H):
    C2=C*C; aH,bH=rates(C,Pp,H,p)
    return np.array([p['Jin']+p['alpha']*Pp/(p['kP']+Pp)*C2/(p['kA']**2+C2)*H-p['beta']*C2/(p['kS']**2+C2)-p['mu']*C,
                     p['gamma']*p['S']/(1+p['S'])+p['rho']*C/(p['kC']+C)-p['lam']*Pp, aH*(1-H)-bH*H])
u=[U[:,0],U[:,1],U[:,2]]; h=[1e-4*np.maximum(1,abs(U[:,0])),1e-3*np.maximum(1,abs(U[:,1])),1e-4*np.ones(n)]
def d2(i,j):
    def sh(a,b):
        v=[x.copy() for x in u]; v[i]=v[i]+a*h[i]; v[j]=v[j]+b*h[j]; return F(*v)
    if i==j: return (sh(1,0)-2*F(*u)+sh(-1,0))/h[i]**2
    return (sh(1,1)-sh(1,-1)-sh(-1,1)+sh(-1,-1))/(4*h[i]*h[j])
pairs=[(0,0,0,0.5),(1,0,1,1.0),(2,0,2,1.0),(3,1,1,0.5),(4,1,2,1.0),(5,2,2,0.5)]
Q=np.zeros((n,3))
for k,i,j,wgt in pairs: Q+=wgt*(d2(i,j)*cov[:,k]).T
f1t=m['f1t'].reshape(n,3); norm=float(m['norm']); g=float(m['g'])
xi=(np.arange(n)-im)*dx
proj=(f1t*Q).sum(axis=1)
delta=-proj.sum()/(norm*g)
print(f"delta (Q term) = {delta:.2f}   [alpha* shift = delta/rho]")
for lo,hi,lab in ((-1e9,-3,'behind pulse (xi<-3)'),(-3,3,'pulse (|xi|<3)'),(3,1e9,'ahead (xi>3)')):
    k=(xi>=lo)&(xi<hi); print(f"  {lab:22s}: {-proj[k].sum()/(norm*g):9.2f}")
for comp,lab in ((0,'C eq'),(1,'P eq'),(2,'H eq')): print(f"  {lab}: {-(f1t[:,comp]*Q[:,comp]).sum()/(norm*g):9.2f}")
np.save('Q_c1.2670.npy',Q)
