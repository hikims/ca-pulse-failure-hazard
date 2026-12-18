"""Reaction terms of the calcium model M0ip3h of the author's Chaos, Solitons & Fractals paper (reference parameter set
REF_ST), transcribed from the C code of that paper (mech=2, nP=1)."""
import numpy as np
REF = dict(S=1.0, alpha=20.0, beta=4.0, gamma=4.2, rho=0.024, mu=0.001, lam=0.001, kS=0.25, kC=0.08, kH=0.15,
           epsH=1000.0, gH=30.0, dH=1e4, qoff=0.0, kP=1.0, kR=1.0, nA=2.0, kA=0.4, Jin=0.02, rC=300.0)
def f(u, p):
    C, P, H = u
    C2 = C*C
    act = C**p['nA']/(p['kA']**p['nA'] + C**p['nA'])
    dC = p['Jin'] + p['alpha']*P/(p['kP']+P)*act*H - p['beta']*C2/(p['kS']**2+C2) - p['mu']*C
    dP = p['gamma']*p['S']/(1+p['S']) + p['rho']*C/(p['kC']+C) - p['lam']*P
    x = p['gH']*P/(p['dH']+P); fP = 1+x; fPq = 1+p['qoff']*x
    fC = 1 + p['rC']*C2/(p['kR']**2+C2)
    Q = p['kH']**2/(p['kH']**2+C2)
    dH = (fP*fC*Q*(1-H) - fPq*fC*(1-Q)*H)/p['epsH']
    return np.array([dC, dP, dH])
def jac(u, p, h=1e-7):
    J = np.zeros((3,3)); f0 = f(u,p)
    for j in range(3):
        v = np.array(u, float); d = h*max(1.0, abs(v[j])); v[j] += d
        J[:,j] = (f(v,p)-f0)/d
    return J
def Hinf(C, P, p):
    x = p['gH']*P/(p['dH']+P); fP = 1+x; fPq = 1+p['qoff']*x
    Q = p['kH']**2/(p['kH']**2+C*C)
    return fP*Q/(fP*Q+fPq*(1-Q))
def rest_states(p, n=4000):
    """all equilibria: scan C, P*(C), H*(C), roots of dC."""
    Cs = np.logspace(-5, 1.5, n)
    def g(C):
        P = (p['gamma']*p['S']/(1+p['S']) + p['rho']*C/(p['kC']+C))/p['lam']
        H = Hinf(C, P, p)
        return f([C, P, H], p)[0], P, H
    vals = np.array([g(c)[0] for c in Cs])
    out = []
    for i in range(n-1):
        if vals[i]*vals[i+1] < 0:
            a, b = Cs[i], Cs[i+1]
            for _ in range(80):
                m = 0.5*(a+b)
                if g(a)[0]*g(m)[0] <= 0: b = m
                else: a = m
            C = 0.5*(a+b); _, P, H = g(C)
            ev = np.linalg.eigvals(jac([C,P,H], p))
            out.append((C, P, H, ev))
    return out
