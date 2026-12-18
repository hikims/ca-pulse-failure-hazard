"""Theory of the noise colour: speed spectrum of the linearised SPDE pulse.
Co-moving linearisation dU = A U dt + noise in H only (cell variance sig_i^2 dt / (rho dx), sig^2 = aH(1-H) + bH H).
Front position as measured in spde.cpp: C crosses half the current peak ahead of the maximum,
  ds = -(dC(xf) - 0.5 dC(xm)) / C'(xf)     (linear interpolation between the two cells around xf).
Speed v = ds/dt, so P_v(w) = w^2 sum_i sig_i^2/(rho dx) |e^T (iw - A)^{-1} e_Hi|^2   (two-sided, per unit f).
Driving-noise spectrum as in noise_spectrum.py: S(w) = rho P_v(w) (w^2 + gam^2), gam = -lambda1.
The last NB = 3 cells (Neumann boundary of the Newton domain) carry no noise, as in reduction.py.
usage: BETA=10 python3 tau_theory.py 1.2670"""
import sys, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from scipy.optimize import least_squares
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

# observable: leading-edge half-peak crossing
im = int(np.argmax(C))
half = 0.5 * C[im]
j = im
while j + 1 < n and C[j + 1] > half:
    j += 1
fr = (C[j] - half) / (C[j] - C[j + 1])
xf = j + fr
Cp = (C[j + 1] - C[j]) / dx
e = np.zeros(3 * n)
e[3 * j] = -(1 - fr) / Cp
e[3 * (j + 1)] = -fr / Cp
e[3 * im] += 0.5 / Cp

# slow decay rate lambda1: eigenvalue of A nearest the prediction, excluding 0 and far-field modes
w_eig = sla.eigs(A, k=8, sigma=0.02, return_eigenvectors=False)
w_eig = np.sort(w_eig.real)[::-1]
print(f"beta={p['beta']} c={c:.4f} alpha={a:.5f}; eigenvalues near 0: {np.round(w_eig[:6], 5)}")
cand = [x for x in w_eig if x < -0.02]
lam1 = cand[0]
gam = -lam1
print(f"  slow rate gamma = {gam:.5f}; front cell {xf:.2f} (max at {im})")

I = sp.identity(3 * n, format='csc')
Hidx = 3 * np.arange(n) + 2
ws = np.concatenate([[0.003, 0.006, 0.01, 0.02], np.linspace(0.05, 2.0, 40), [2.5, 3.0, 4.0]])
Sw = []
for w in ws:
    lu = sla.splu((1j * w * I - A).T.tocsc())
    z = lu.solve(e.astype(complex))
    Pv = w**2 * np.sum(sig2 * np.abs(z[Hidx])**2) / dx         # rho = 1
    Sw.append(Pv * (w**2 + gam**2))
Sw = np.array(Sw)
for w, s in zip(ws, Sw):
    if w in (0.003, 0.01, 0.05) or abs(w - 0.3) < 0.03 or abs(w - 0.5) < 0.03 or abs(w - 0.8) < 0.03 \
            or abs(w - 1.2) < 0.03 or abs(w - 2.0) < 0.01 or w >= 2.5:
        print(f"  w={w:6.3f}  S(w)={s:8.4f}  S/S0={s/Sw[0]:.3f}")
k = ws <= 1.5
f = least_squares(lambda x: np.log(x[0] / (1 + (ws[k] * x[1])**2)) - np.log(Sw[k]), [Sw[0], 0.7], bounds=([0, 0], [100, 20]))
var = None
# second-moment definition: S(w)/S(0) = 1 - w^2 tc^2 + ...
k2 = ws <= 0.3
slope = np.polyfit(ws[k2]**2, Sw[k2] / Sw[0], 1)[0]
print(f"  S(0) = {Sw[0]:.3f};  OU fit over w <= 1.5: S0 = {f.x[0]:.3f}, tc = {f.x[1]:.3f};  small-w tc = {np.sqrt(max(-slope, 0)):.3f}")
np.savetxt(f'tau_theory_b{p["beta"]:g}_c{tag}.txt', np.c_[ws, Sw], header=f'w S(w)  gamma={gam}')
