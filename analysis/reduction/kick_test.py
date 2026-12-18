import numpy as np
from reduction import load_jac
m=np.load('modes_c1.2670.npz'); A=load_jac('jac_c1.2670.txt').tocsr(); U=m['U']; n=len(U); im=int(m['im']); dx=float(m['dx']); c=float(m['c']); lam1=float(m['lam1'])
xi=(np.arange(n)-im)*dx; L=np.fromfile('of_all.bin')  # rebuild L
C=U[:,0]; half=0.5*C[im]; j=im
while C[j+1]>half: j+=1
fr=(C[j]-half)/(C[j]-C[j+1]); slope=(C[j+1]-C[j])/dx
L=np.zeros(3*n); L[3*j]+=-(1-fr)/slope; L[3*(j+1)]+=-fr/slope; L[3*im]+=0.5/slope
f1=m['f1t']/np.exp(lam1*np.clip(np.repeat(xi,3)-3,0,None)/c); norm=f1@m['Uc']
print("domain: xi from",xi[0],"to",xi[-1])
dt=0.0005
for x0 in (-1.0,1.0,3.0,10.0,30.0):
    i0=im+int(round(x0/dx)); w=np.zeros(3*n); w[3*i0+2]=1.0; qp=f1[3*i0+2]/norm
    T=x0/c+60 if x0>0 else 60; ts=[];ds=[]
    for s in range(int(T/dt)):
        w=w+dt*(A@w)
        if s%400==0: ts.append(s*dt); ds.append(L@w)
    ts=np.array(ts); ds=np.array(ds); v=np.gradient(ds,ts)
    k=(ts>ts[-1]-30)&(ts<ts[-1]-5); amp=np.exp(np.polyfit(ts[k],np.log(np.abs(v[k])+1e-300),1))
    tt=ts[k][len(ts[k])//2]; vm=np.interp(tt,ts,v)
    print(f"H kick at xi={x0:5.1f}: late speed v(t={tt:.0f}) = {vm:+.4e};  f1 prediction q = {qp*np.exp(lam1*tt):+.4e};  ratio {vm/(qp*np.exp(lam1*tt)):.3f}")
