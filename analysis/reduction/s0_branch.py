"""Along the whole branch (q = c - c_fold from about -0.30 to +0.28): slow eigenvalue lambda1(q), tracked by
continuity outward from the fold; branch slope alpha_b'(q); g(q) = -lambda1 / alpha_b'(q) (identity of the
normal form drift b = g (mu - (alpha_b(q) - alpha*)) at its equilibria); and the translation-normalised
zero-frequency speed noise S_eff(q) = gamma^2 P_v(omega -> 0), gamma = -lambda1 (an effective closure: it contains
amplitude noise plus phase-amplitude cross terms, exact amplitude noise only at the fold).
Also prints the second slowest pulse eigenvalue (to see where the one-mode picture degrades).
usage: BETA=9 python3 s0_branch.py  ->  s0branch_b9.txt;  MODEL=atri python3 s0_branch.py -> s0branch_atri.txt"""
import glob, os, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from reduction import load_prof, load_jac, rates, P, RD, MODEL

B = 'atri' if MODEL == 'atri' else int(P['beta'])
BDIR = 'atri' if MODEL == 'atri' else f'beta{B}'
br = np.genfromtxt(f'../../deterministic/continuation/results/{BDIR}/branch_dx=0.05_L=300.csv', delimiter=',', names=True)
o = np.argsort(br['c']); cb, ab = br['c'][o], br['alpha'][o]
k = np.argmin(ab); cf = np.polyfit(cb[k - 10:k + 11], ab[k - 10:k + 11], 2); CF = -cf[1] / (2 * cf[0])
slope = np.gradient(ab, cb)
jd = '.' if RD == '.' else RD
tags = sorted(os.path.basename(f)[5:-4] for f in glob.glob(f'{jd}/jac_c*.txt'))
tags = [t for t in tags if os.path.exists(f'{RD}/prof/prof_c{t}.txt')]
qs = np.array([float(t) - CF for t in tags])
W = 0.002


def eig_near(A, sigma, k, vecs, k_atri):
    """Eigenvalues of A nearest sigma. Atri (2026-12-18): a cluster of complex far-field eigenvalues near
    -0.55 +- 0.2i stalls ARPACK when it has to resolve the cluster: shift-and-invert is applied explicitly and only the
    k_atri eigenvalues nearest sigma are computed (2 for lambda_1: lambda_1 and translation; 1 for the translation
    mode), with a fixed start vector; lam2 is then nan."""
    if MODEL != 'atri':
        return sla.eigs(A, k=k, sigma=sigma, return_eigenvectors=vecs)
    lu = sla.splu((A - sigma * sp.identity(A.shape[0], format='csc')).tocsc())
    op = sla.LinearOperator(A.shape, matvec=lu.solve, dtype=float)
    out = sla.eigs(op, k=k_atri, ncv=40, which='LM', maxiter=20000, v0=np.ones(A.shape[0]),
                   return_eigenvectors=vecs)
    if vecs:
        return sigma + 1 / out[0], out[1]
    return sigma + 1 / out


res = {}
# order: outward from the fold on each side
order = [i for i in np.argsort(np.abs(qs))]
done_pos, done_neg = [], []
for i in order:
    t, q = tags[i], qs[i]
    c, a, dx, U = load_prof(f'{RD}/prof/prof_c{t}.txt')
    A = load_jac(f'{jd}/jac_c{t}.txt').tocsc()
    n = len(U); p = dict(P); p['alpha'] = a
    C, Pp, H = U[:, 0], U[:, 1], U[:, 2]
    aH, bH = rates(C, Pp, H, p)
    s2 = aH * (1 - H) + bH * H; s2[n - 3:] = 0
    sl = np.interp(c, cb, slope)
    side = done_pos if q > 0 else done_neg
    if side:  # linear extrapolation of lambda1 from the two nearest computed sections on this side
        pts = sorted(side, key=lambda x: abs(x[0] - q))[:2]
        if len(pts) == 2 and pts[0][0] != pts[1][0]:
            pred = pts[0][1] + (pts[1][1] - pts[0][1]) / (pts[1][0] - pts[0][0]) * (q - pts[0][0])
        else:
            pred = pts[0][1] * q / pts[0][0]
    else:
        pred = -float(os.environ.get('G0', '0.74')) * sl
    ev = eig_near(A, pred + 1e-3, 8, False, 2)
    evr = [x for x in ev if abs(x.real) > 1e-4 and abs(x.imag) < 1e-6]
    lam1 = min(evr, key=lambda x: abs(x.real - pred)).real
    others = sorted([x for x in ev if abs(x - lam1) > 1e-6 and abs(x.real) > 0.01], key=lambda x: abs(x - lam1))
    lam2 = others[0] if others else np.nan
    side.append((q, lam1))
    gam = -lam1
    Ug = np.gradient(U, dx, axis=0).reshape(-1)
    wr, vr = eig_near(A, 1e-7, 3, True, 1)
    v0 = np.real(vr[:, int(np.argmin(abs(wr)))]); v0 = v0 * ((-Ug) @ v0) / (v0 @ v0)
    im = int(np.argmax(C)); L = 0.5 * C[im]; j = im
    while j + 1 < n and C[j + 1] > L:
        j += 1
    if j >= n - 1:  # half the peak lies below the rest level (smallest slow pulses of the Atri branch): no position
        print(f"c={t} q={q:+.4f}: half-peak level below the rest state, section skipped", flush=True)
        continue
    fr = (C[j] - L) / (C[j] - C[j + 1]); Cp = (C[j + 1] - C[j]) / dx
    e = np.zeros(3 * n); e[3 * j] = -(1 - fr) / Cp; e[3 * (j + 1)] = -fr / Cp; e[3 * im] += 0.5 / Cp
    e = e / (e @ v0)
    z = sla.splu((1j * W * sp.identity(3 * n, format='csc') - A).T.tocsc()).solve(e.astype(complex))[2::3]
    S = W**2 * np.sum(s2 * np.abs(z)**2) / dx * (W**2 + gam**2)
    res[t] = (q, lam1, pred, sl, -lam1 / sl, S, lam2)
    print(f"c={t} q={q:+.4f} lambda1={lam1:+.5f} (pred {pred:+.5f}) alpha_b'={sl:+.5f} g={-lam1/sl:.4f} "
          f"S_eff={S:.4f} next eig {lam2:.4f}", flush=True)
with open(f's0branch_{B}.txt' if MODEL == 'atri' else f's0branch_b{B}.txt', 'w') as f:
    f.write(f"# beta={B} c_fold(branch)={CF:.5f}\n# tag q lambda1 alpha_b_slope g S_eff lam2_re lam2_im\n")
    for t in sorted(res, key=lambda x: res[x][0]):
        q, l1, pr, sl, g, S, l2 = res[t]
        f.write(f"{t} {q:.5f} {l1:.6f} {sl:.6f} {g:.5f} {S:.5f} {np.real(l2):.5f} {np.imag(l2):.5f}\n")
