"""numerical sensitivity of the linear-theory S(0) (tau_theory.py): frequency of the omega -> 0 limit,
number of noise-free boundary cells NB, half-max vs other level for the observable.  usage: BETA=10 python3 s0_sens.py 1.2670"""
import sys, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from reduction import load_prof, load_jac, rates, P, RD

tag = sys.argv[1]
c, a, dx, U = load_prof(f'{RD}/prof/prof_c{tag}.txt')
A = load_jac(f'{RD}/jac_c{tag}.txt').tocsc()
n = len(U); p = dict(P); p['alpha'] = a
C, Pp, H = U[:, 0], U[:, 1], U[:, 2]
aH, bH = rates(C, Pp, H, p)
sig2_full = aH * (1 - H) + bH * H
w_eig = np.sort(sla.eigs(A, k=8, sigma=0.02, return_eigenvectors=False).real)[::-1]
cand = [x for x in w_eig if abs(x) > 0.02 and x > -0.5]
gam = -min(cand, key=lambda x: abs(x)) if False else -[x for x in w_eig if x < -0.02][0]
I = sp.identity(3 * n, format='csc'); Hidx = 3 * np.arange(n) + 2


def obs(level):
    im = int(np.argmax(C)); lv = level * C[im]; j = im
    while j + 1 < n and C[j + 1] > lv:
        j += 1
    fr = (C[j] - lv) / (C[j] - C[j + 1]); Cp = (C[j + 1] - C[j]) / dx
    e = np.zeros(3 * n); e[3 * j] = -(1 - fr) / Cp; e[3 * (j + 1)] = -fr / Cp; e[3 * im] += level / Cp
    return e


def S(w, e, NB):
    s2 = sig2_full.copy()
    if NB: s2[n - NB:] = 0
    z = sla.splu((1j * w * I - A).T.tocsc()).solve(e.astype(complex))
    return w**2 * np.sum(s2 * np.abs(z[Hidx])**2) / dx * (w**2 + gam**2)


print(f"tag {tag}: c={c:.4f} alpha={a:.5f} gamma={gam:.5f}, n={n}, dx={dx}")
e = obs(0.5)
for w in (0.0003, 0.001, 0.003, 0.01):
    print(f"  w={w:<7g} NB=3: S={S(w, e, 3):.4f}")
for NB in (0, 1, 3, 6, 20, 100):
    print(f"  NB={NB:3d} (w=0.003): S={S(0.003, e, NB):.4f}")
for lv in (0.3, 0.5, 0.7):
    print(f"  level {lv}: S={S(0.003, obs(lv), 3):.4f}")
# where does the noise come from: cumulative share of S by position relative to the peak
s2 = sig2_full.copy(); s2[n - 3:] = 0
z = sla.splu((1j * 0.003 * I - A).T.tocsc()).solve(e.astype(complex))
h = 0.003**2 * s2 * np.abs(z[Hidx])**2 / dx * (0.003**2 + gam**2)
im = int(np.argmax(C)); xi = (np.arange(n) - im) * dx
for lim in (-50, -10, 0, 10, 50, 1e9):
    print(f"  share from xi < {lim:g}: {h[xi < lim].sum() / h.sum():.3f}")
print(f"  domain: xi from {xi[0]:.1f} to {xi[-1]:.1f}")
