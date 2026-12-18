"""S(0) of three front observables, each normalised so that a pure translation (exact null vector) reads 1, (C level 0.3/0.5/0.7 of the peak) at several branch points q = c - c*.
Linear theory: S_obs(0) = S_q + 2 gamma C_obs + gamma^2 D_obs (cross terms with the translation mode), so the
observables should agree only at the fold (gamma -> 0).  usage: BETA=10 python3 s0_fold.py tag1 tag2 ..."""
import sys, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from reduction import load_prof, load_jac, rates, P, RD, fold_params

cs, As, kap = fold_params()
LEVELS = (0.3, 0.5, 0.7)
W = 0.002
for tag in sys.argv[1:]:
    c, a, dx, U = load_prof(f'{RD}/prof/prof_c{tag}.txt')
    A = load_jac(f'{RD}/jac_c{tag}.txt' if RD != '.' else f'jac_c{tag}.txt').tocsc()
    n = len(U); p = dict(P); p['alpha'] = a
    C, Pp, H = U[:, 0], U[:, 1], U[:, 2]
    aH, bH = rates(C, Pp, H, p)
    s2 = aH * (1 - H) + bH * H
    s2[n - 3:] = 0
    # slow pulse eigenvalue: the one nearest the prediction -2 g kappa q (g ~ 0.74), searched around the prediction
    pred = -2 * 0.74 * kap * (c - cs)
    ev = sla.eigs(A, k=6, sigma=pred + 1e-3, return_eigenvectors=False).real
    lam1 = min([x for x in ev if abs(x) > 1e-4], key=lambda x: abs(x - pred))
    gam = -lam1
    # exact discrete translation vector (right null vector), scaled to -U' in least squares
    Ug = np.gradient(U, dx, axis=0).reshape(-1)
    wr, vr = sla.eigs(A, k=3, sigma=1e-7)
    v0 = np.real(vr[:, int(np.argmin(abs(wr)))]); v0 = v0 * ((-Ug) @ v0) / (v0 @ v0)
    lu = sla.splu((1j * W * sp.identity(3 * n, format='csc') - A).T.tocsc())
    im = int(np.argmax(C))
    out = []
    for lv in LEVELS:
        L = lv * C[im]; j = im
        while j + 1 < n and C[j + 1] > L:
            j += 1
        fr = (C[j] - L) / (C[j] - C[j + 1]); Cp = (C[j + 1] - C[j]) / dx
        e = np.zeros(3 * n); e[3 * j] = -(1 - fr) / Cp; e[3 * (j + 1)] = -fr / Cp; e[3 * im] += lv / Cp
        e = e / (e @ v0)          # unit response to a pure translation
        z = lu.solve(e.astype(complex))[2::3]
        out.append(W**2 * np.sum(s2 * np.abs(z)**2) / dx * (W**2 + gam**2))
    print(f"q={c-cs:+.4f} gamma={gam:+.5f} (pred {-pred:+.5f})  S(0) levels 0.3/0.5/0.7: " + " ".join(f"{v:.4f}" for v in out), flush=True)
