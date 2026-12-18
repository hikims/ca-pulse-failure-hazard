"""higher-order terms of the fold normal form along the beta-10 branch (both sides of the fold).
For one profile tag: q = c - c*, alpha_b(q) - alpha*, slow eigenvalue lambda1 (nearest -2 g0 kap q), g from the
left eigenvector (g = f1.F_alpha / f1.U_c, U_c from the bordered solve), and the zero-frequency noise S(0) from the
linear transfer function of the lead half-max observable at w = 0.02 (above the far-field rates 0.001, 0.0067).
usage: python3 highorder.py 1.2970 [BETA env as in reduction.py]"""
import sys, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from reduction import load_prof, load_jac, rates, P, RD, fold_params

tag = sys.argv[1]
c, a, dx, U = load_prof(f'{RD}/prof/prof_c{tag}.txt')
A = load_jac(f'{RD}/jac_c{tag}.txt').tocsc()
n = len(U)
p = dict(P)
p['alpha'] = a
cs, As, kap = fold_params()
q = c - cs
C, Pp, H = U[:, 0], U[:, 1], U[:, 2]
Up = np.gradient(U, dx, axis=0)
Up[0] = 0
Up[-1] = 0
Upv = Up.reshape(-1)
Fa = np.zeros_like(U)
Fa[:, 0] = Pp / (p['kP'] + Pp) * C**2 / (p['kA']**2 + C**2) * H
Fav = Fa.reshape(-1)
aH, bH = rates(C, Pp, H, p)
sig2 = aH * (1 - H) + bH * H
sig2[n - 3:] = 0.0

# slow eigenvalue: nearest the normal-form prediction, excluding 0 and the far-field rates
pred = -2 * 0.73 * kap * q
wr, vr = sla.eigs(A, k=10, sigma=pred + 1e-3, tol=1e-12, maxiter=20000)
ok = [k for k in range(len(wr)) if abs(wr[k]) > 1e-3 * 0 + 0.012]
k1 = min(ok, key=lambda k: abs(wr[k].real - pred))
lam1 = wr[k1].real
wl, vl = sla.eigs(A.T.tocsc(), k=10, sigma=lam1 + 1e-4, tol=1e-12, maxiter=20000)
f1 = np.real(vl[:, int(np.argmin(abs(wl - lam1)))])

# bordered solve for U_c (dalpha/dc from the branch: 2 kap q at lowest order is replaced by the branch slope)
d = np.genfromtxt(f'../../deterministic/continuation/results/beta{p["beta"]:g}/branch_dx=0.05_L=300.csv', delimiter=',', names=True)
o = np.argsort(d['c'])
cc, aa = d['c'][o], d['alpha'][o]
dadc = np.interp(c, cc[1:-1], (aa[2:] - aa[:-2]) / (cc[2:] - cc[:-2]))
M = sp.bmat([[A, sp.csc_matrix(Upv[:, None])], [sp.csc_matrix(Upv[None, :]), None]]).tocsc()
Uc = sla.spsolve(M, np.concatenate([-Upv - Fav * dadc, [0.0]]))[:-1]
g = (f1 @ Fav) / (f1 @ Uc)

# S(0) from the lead half-max observable
im = int(np.argmax(C))
half = 0.5 * C[im]
j = im
while j + 1 < n and C[j + 1] > half:
    j += 1
fr = (C[j] - half) / (C[j] - C[j + 1])
Cp = (C[j + 1] - C[j]) / dx
e = np.zeros(3 * n)
e[3 * j] = -(1 - fr) / Cp
e[3 * (j + 1)] = -fr / Cp
e[3 * im] += 0.5 / Cp
w = 0.02
z = sla.splu((1j * w * sp.identity(3 * n, format='csc') - A).T.tocsc()).solve(e.astype(complex))
S0 = w**2 * np.sum(sig2 * np.abs(z[3 * np.arange(n) + 2])**2) / dx * (w**2 + lam1**2)
print(f"q={q:+.4f} dalpha_b={a-As:.6f} dalpha/dc={dadc:+.5f} lambda1={lam1:+.5f} g={g:.4f} "
      f"g_from_slope={-lam1/dadc if abs(dadc) > 1e-6 else float('nan'):.4f} S0={S0:.3f}")
