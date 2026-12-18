"""observable-free zero-frequency noise of the speed: S(0) = gamma^2 D_t, where D_t is the position diffusion
of the pulse, D_t = sum_i sig_i^2 f0_H,i^2 / dx / (f0 . (-U'))^2 with f0 the left null vector (translation adjoint).
Compared with the transfer-function S(0) of the half-max observable, renormalised by e.(-U').
usage: BETA=10 python3 s0_adjoint.py tag ..."""
import sys, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from reduction import load_prof, load_jac, rates, P, RD, fold_params

cs, As, kap = fold_params()
for tag in sys.argv[1:]:
    c, a, dx, U = load_prof(f'{RD}/prof/prof_c{tag}.txt')
    A = load_jac(f'{RD}/jac_c{tag}.txt' if RD != '.' else f'jac_c{tag}.txt').tocsc()
    n = len(U); p = dict(P); p['alpha'] = a
    C, Pp, H = U[:, 0], U[:, 1], U[:, 2]
    aH, bH = rates(C, Pp, H, p)
    s2 = aH * (1 - H) + bH * H
    s2[n - 3:] = 0
    Ug = np.gradient(U, dx, axis=0).reshape(-1)
    wl, vl = sla.eigs(A.T.tocsc(), k=10, sigma=0.0005, tol=1e-12, maxiter=20000)
    wr, vr = sla.eigs(A, k=10, sigma=0.0005, tol=1e-12, maxiter=20000)
    # translation: right eigenvector most parallel to U'
    ov = [abs(np.vdot(vr[:, k], Ug)) / np.linalg.norm(vr[:, k]) / np.linalg.norm(Ug) for k in range(len(wr))]
    k0 = int(np.argmax(ov)); v0 = np.real(vr[:, k0] * np.exp(-1j * np.angle(vr[:, k0] @ Ug)))
    v0 = -v0 * (v0 @ Ug) / (v0 @ v0) / ((v0 @ Ug) / (v0 @ v0)) ** 2 if False else -v0 * (Ug @ v0) / (v0 @ v0) ** 1 / ((Ug @ v0) / (v0 @ v0)) ** 2
    # v0 scaled so that v0 ~ -U' in least squares
    v0 = v0 / ((-Ug) @ v0 / (v0 @ v0))
    kl = int(np.argmin(abs(wl - wr[k0]))); f0 = np.real(vl[:, kl] * np.exp(-1j * np.angle(vl[:, kl] @ v0)))
    f0 = f0 / (f0 @ v0)
    Dt = np.sum(s2 * f0[2::3] ** 2) / dx
    pred = -2 * 0.74 * kap * (c - cs)
    lam1 = min([x.real for x in wr if abs(x.real) > 1e-4], key=lambda x: abs(x - pred))
    gam = -lam1
    # translation adjoint tail check: share of D_t from the last 10 % of the domain
    im = int(np.argmax(C)); xi = (np.arange(n) - im) * dx
    h = s2 * f0[2::3] ** 2 / dx
    print(f"q={c-cs:+.4f} gamma={gam:+.5f} (pred {-pred:+.5f}) eig0={wr[k0].real:+.1e} D_t={Dt:9.3f}  "
          f"gamma^2 D_t = {gam**2*Dt:.4f}   share xi>10: {h[xi>10].sum()/h.sum():.3f}, xi<-10: {h[xi<-10].sum()/h.sum():.3f}", flush=True)
