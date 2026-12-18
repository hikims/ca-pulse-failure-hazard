"""Is the roll-off of the driving-noise spectrum near w ~ 1 a property of the observable (how the pulse position is read)
or of the noise that moves q?  Same linear theory as tau_theory.py, four position observables:
  lead  : C crosses half the peak ahead of the maximum (as spde.cpp)
  trail : C crosses half the peak behind the maximum
  peak  : position of the maximum, s = -dC'(xm)/C''(xm)
  proj  : L2 projection on the translation profile, s = -<C', dC>/<C', C'> (over the whole domain)
For each: S(w) = rho P_v(w) (w^2 + gam^2).  usage: BETA=10 python3 obs_spectrum.py 1.2670"""
import sys, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from reduction import load_prof, load_jac, rates, P, RD

tag = sys.argv[1]
c, a, dx, U = load_prof(f'{RD}/prof/prof_c{tag}.txt')
A = load_jac(f'{RD}/jac_c{tag}.txt').tocsc()
n = len(U)
p = dict(P)
p['alpha'] = a
C, Pp, H = U[:, 0], U[:, 1], U[:, 2]
aH, bH = rates(C, Pp, H, p)
sig2 = aH * (1 - H) + bH * H
sig2[n - 3:] = 0.0
im = int(np.argmax(C))
half = 0.5 * C[im]


def crossing(step):
    j = im
    while 0 < j + step < n and C[j + step] > half:
        j += step
    k = j + step
    fr = (C[j] - half) / (C[j] - C[k])
    Cp = (C[k] - C[j]) / (step * dx)
    e = np.zeros(3 * n)
    e[3 * j] = -(1 - fr) / Cp
    e[3 * k] = -fr / Cp
    e[3 * im] += 0.5 / Cp
    return e


obs = {'lead': crossing(+1), 'trail': crossing(-1)}
e = np.zeros(3 * n)
C2 = (C[im + 1] - 2 * C[im] + C[im - 1]) / dx**2
e[3 * (im + 1)] = -1 / (2 * dx) / C2
e[3 * (im - 1)] = +1 / (2 * dx) / C2
obs['peak'] = e
Cp = np.gradient(C, dx)
e = np.zeros(3 * n)
e[0::3] = -Cp / (Cp @ Cp)
obs['proj'] = e

lam = sla.eigs(A, k=8, sigma=0.02, return_eigenvectors=False)
gam = -[x for x in np.sort(lam.real)[::-1] if x < -0.02][0]
print(f"beta={p['beta']:g} c={c:.4f}, gamma={gam:.5f}")
I = sp.identity(3 * n, format='csc')
Hidx = 3 * np.arange(n) + 2
ws = np.array([0.003, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.2, 1.5, 2.0, 2.5, 3.0])
E = np.array(list(obs.values())).T.astype(complex)
res = np.zeros((len(ws), len(obs)))
for i, w in enumerate(ws):
    Z = sla.splu((1j * w * I - A).T.tocsc()).solve(E)
    Pv = w**2 * np.sum(sig2[:, None] * np.abs(Z[Hidx, :])**2, axis=0) / dx
    res[i] = Pv * (w**2 + gam**2)
print("   w     " + "  ".join(f"{k:>14s}" for k in obs))
for w, r in zip(ws, res):
    print(f"  {w:5.3f}  " + "  ".join(f"{x:7.3f} ({x/res[0, j]:.2f})" for j, x in enumerate(r)))
np.savetxt(f'obs_spectrum_b{p["beta"]:g}_c{tag}.txt', np.c_[ws, res], header='w ' + ' '.join(obs) + f'  gamma={gam}')
