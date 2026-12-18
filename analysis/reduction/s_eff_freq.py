"""frequency plateau of S_eff = gamma^2 P_v(W) (translation-normalised half-max observable, s0_branch.py) at
W = 0.0005, 0.001, 0.002, 0.004 on near-fold and mid-branch sections.  usage: BETA=10 python3 s_eff_freq.py tag ..."""
import sys, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from reduction import load_prof, load_jac, rates, P, RD

jd = '.' if RD == '.' else RD
tb = np.loadtxt(f"s0branch_b{int(P['beta'])}.txt", usecols=(0, 1, 2))
for tag in sys.argv[1:]:
    row = tb[np.argmin(abs(tb[:, 0] - float(tag)))]
    q, lam1 = row[1], row[2]
    gam = -lam1
    c, a, dx, U = load_prof(f'{RD}/prof/prof_c{tag}.txt')
    A = load_jac(f'{jd}/jac_c{tag}.txt').tocsc()
    n = len(U); p = dict(P); p['alpha'] = a
    C, Pp, H = U[:, 0], U[:, 1], U[:, 2]
    aH, bH = rates(C, Pp, H, p)
    s2 = aH * (1 - H) + bH * H; s2[n - 3:] = 0
    Ug = np.gradient(U, dx, axis=0).reshape(-1)
    wr, vr = sla.eigs(A, k=3, sigma=1e-7)
    v0 = np.real(vr[:, int(np.argmin(abs(wr)))]); v0 = v0 * ((-Ug) @ v0) / (v0 @ v0)
    im = int(np.argmax(C)); L = 0.5 * C[im]; j = im
    while j + 1 < n and C[j + 1] > L:
        j += 1
    fr = (C[j] - L) / (C[j] - C[j + 1]); Cp = (C[j + 1] - C[j]) / dx
    e = np.zeros(3 * n); e[3 * j] = -(1 - fr) / Cp; e[3 * (j + 1)] = -fr / Cp; e[3 * im] += 0.5 / Cp
    e = e / (e @ v0)
    I = sp.identity(3 * n, format='csc')
    out = []
    for W in (0.0005, 0.001, 0.002, 0.004):
        z = sla.splu((1j * W * I - A).T.tocsc()).solve(e.astype(complex))[2::3]
        out.append(W**2 * np.sum(s2 * np.abs(z)**2) / dx * (W**2 + gam**2))
    print(f"beta={int(P['beta'])} q={q:+.4f} gamma={gam:+.4f}: S_eff(W=0.0005/0.001/0.002/0.004) = "
          + " ".join(f"{v:.4f}" for v in out) + f"   spread {100 * (max(out) - min(out)) / out[2]:.3f} %", flush=True)
