"""POST-HOC probe (2026-12-18, after the second-model ensembles): how flat is the slow-mode noise spectrum over the
frequencies of the slow mode itself? For a pulse section q, R(omega) = (omega^2 + gamma^2) Phi_v(omega) rho / S_eff,
with gamma = -lambda1(q) and S_eff the zero-frequency value of eq. (seff) (same position functional, same cells).
R = 1 for all omega means white noise for the slow mode (the closure of the paper); R < 1 at omega ~ gamma means
low-pass (coloured) noise, which weakens the noise felt along an escape path of duration ~ 1/gamma.
usage: python3 colour_probe.py (first model, beta 10);  MODEL=atri python3 colour_probe.py -> audit/colour_probe_*.txt"""
import glob
import os

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

from reduction import MODEL, P, RD, load_jac, load_prof, rates

TAB = "s0branch_atri.txt" if MODEL == "atri" else "s0branch_b10.txt"
tb = np.loadtxt(TAB, usecols=(0, 1, 2, 5))             # tag, q, lambda1, S_eff
out = [__doc__, f"model {'atri' if MODEL == 'atri' else 'first, beta 10'}; R(omega) at omega / gamma = 0.25 0.5 1 2"]
for qt in (0.02, 0.06, 0.10, 0.15):
    tag, q, lam1, seff = tb[np.argmin(np.abs(tb[:, 1] - qt))]
    t = f"{tag:.4f}"
    c, a, dx, U = load_prof(f"{RD}/prof/prof_c{t}.txt")
    A = load_jac(f"{RD}/jac_c{t}.txt").tocsc()
    n = len(U)
    p = dict(P)
    p["alpha"] = a
    C, Pp, H = U[:, 0], U[:, 1], U[:, 2]
    aH, bH = rates(C, Pp, H, p)
    s2 = aH * (1 - H) + bH * H
    s2[n - 3:] = 0
    # translation mode by inverse iteration from -U'
    Ug = np.gradient(U, dx, axis=0).reshape(-1)
    lu = sla.splu((A - 1e-7 * sp.identity(3 * n, format="csc")).tocsc())
    v0 = -Ug.copy()
    for _ in range(6):
        v0 = lu.solve(v0)
        v0 /= np.linalg.norm(v0)
    v0 = v0 * ((-Ug) @ v0) / (v0 @ v0)
    im = int(np.argmax(C))
    L = 0.5 * C[im]
    j = im
    while j + 1 < n and C[j + 1] > L:
        j += 1
    fr = (C[j] - L) / (C[j] - C[j + 1])
    Cp = (C[j + 1] - C[j]) / dx
    e = np.zeros(3 * n)
    e[3 * j] = -(1 - fr) / Cp
    e[3 * (j + 1)] = -fr / Cp
    e[3 * im] += 0.5 / Cp
    e = e / (e @ v0)
    gam = -lam1

    def spec(w):
        z = sla.splu((1j * w * sp.identity(3 * n, format="csc") - A).T.tocsc()).solve(e.astype(complex))[2::3]
        return w**2 * np.sum(s2 * np.abs(z)**2) / dx * (w**2 + gam**2)

    s0 = spec(0.002)
    vals = [spec(f * gam) / s0 for f in (0.25, 0.5, 1.0, 2.0)]
    out.append(f"q {q:+.4f} gamma {gam:.4f} S_eff {s0:.4f} (table {seff:.4f}): R = "
               + " ".join(f"{v:.3f}" for v in vals))
    print(out[-1], flush=True)
open(f"audit/colour_probe_{'atri' if MODEL == 'atri' else 'b10'}.txt", "w").write("\n".join(out) + "\n")
