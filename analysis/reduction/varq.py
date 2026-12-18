"""speed fluctuations of the SPDE pulse vs the linear normal form.
v_k = (x_{k+1}-x_k)/tau; for an OU q with rate gam: Cov(v_k, v_{k+m}) = Var q * e^{-gam tau m} * 2(cosh(gam tau)-1)/(gam tau)^2, m >= 1.
lag 0 also contains phase diffusion and interpolation error, so it is left out."""
import numpy as np, glob, re, sys
DIR=sys.argv[1] if len(sys.argv)>1 else 'varq'
from scipy.optimize import curve_fit
g,kap,S_th=0.73,2.0234,6.76; tau=0.5; burn=100.0; mmax=60
print(f"{'rho':>7} {'mu':>7} {'nsurv':>5} {'cbar':>7} {'q0':>6} | {'Var q meas':>10} {'gam meas':>8} | {'gam th':>7} {'Var q th':>9} | S_meas = 2 rho gam_meas Var q")
out=[]
for f in sorted(glob.glob(f'../../stochastic/spde/results/{DIR}/*_x.bin')):
    mu,rho=re.search(r'mu([0-9.]+)_rho([0-9e.]+?)(?:_n\d)?_x',f).groups(); mu=float(mu); rho=float(rho)
    tf=np.genfromtxt(f.replace('_x.bin','_rep.csv'),delimiter=',',names=True)['tfail']
    raw=open(f,'rb').read(); p=0; V=[]
    for r in range(len(tf)):
        m=int(np.frombuffer(raw[p:p+4],np.int32)[0]); p+=4; x=np.frombuffer(raw[p:p+8*m],np.float64); p+=8*m
        if tf[r]>=0: continue
        V.append(np.diff(x[int(burn/tau):])/tau)
    V=np.array(V); cbar=V.mean(); dv=V-V.mean(axis=1,keepdims=True)
    cov=np.array([np.mean(dv[:,:dv.shape[1]-k]*dv[:,k:]) for k in range(mmax+1)])
    q0=np.sqrt(mu/kap); gth=2*g*kap*q0
    fn=lambda m,A,gm: A*np.exp(-gm*tau*m)*2*(np.cosh(gm*tau)-1)/(gm*tau)**2
    ms=np.arange(1,mmax+1); (A,gm),_=curve_fit(fn,ms,cov[1:],p0=[cov[1],gth],maxfev=20000)
    vth=S_th/(2*rho*gth)
    print(f"{f.split('/')[-1][:-6]:26s} {rho:7.0e} {mu:7.4f} {len(V):5d} {cbar:7.4f} {q0:6.3f} | {A:10.3e} {gm:8.4f} | {gth:7.4f} {vth:9.3e} | {2*rho*gm*A:7.2f}   (lag0 {cov[0]:.2e})")
    out.append((rho,mu,len(V),cbar,A,gm,gth,vth,2*rho*gm*A))
np.savetxt(f'{DIR}_summary.csv',np.array(out),delimiter=',',header='rho,mu,nsurv,cbar,varq_meas,gam_meas,gam_th,varq_th,S_meas',comments='')
