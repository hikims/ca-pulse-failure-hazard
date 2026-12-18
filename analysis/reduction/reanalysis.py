"""Reanalysis of the stored failure times (MATCOM revision, 2026-12-17), no new simulations.

Ensembles: as make_numbers.py (recompute_existing.SETS), predictions with the adopted predictor (tables
s0branch_bB.txt, absorbing point -0.5; predictor_audit.py).  Profile-likelihood intervals of p by root finding.
1. Start of the late window t0 = 25, 50, 100, 200 (the ensemble set is the one selected at t0 = 50, i.e. at most 19
   failures before t = 50), and the exclusion rule (at most 9, 19 or 39 early failures, or none): pooled simulated /
   predicted ratios near the fold (rho >= 1e4) and on the far side (rho <= 4e3) per beta.
2. Activation exponent p by Poisson maximum likelihood over every ensemble, zero-failure ensembles included:
   n ~ Poisson(r E), ln r = c0 + c1 ln rho + a ln mu - b rho mu^p, with a = 0 (as the least-squares fit of the
   paper) or a = 1/2 (the Kramers prefactor g sqrt(kappa mu) / pi); profile likelihood interval of p; folds moved
   by +-2e-5.
3. Bootstrap (1000 replicates): trajectory indices are resampled jointly over all ensembles of a beta (trajectory j
   of a run with seed s has the stream of (s, j), and several scans share a seed), so the dependence through shared
   random streams is kept; p (a = 1/2) and the pooled ratios.
usage: python3 reanalysis.py > audit/reanalysis.txt"""
import glob
import re

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import chi2

from predictor_audit import ln_rate, model
from recompute_existing import SETS

RNG = np.random.default_rng(20261217)
NBOOT = int(__import__("os").environ.get("NBOOT", "1000"))


def read_sets(B):
    """Per-trajectory failure times of every ensemble file of beta B: list of (folder, rho, alpha, T, tfail)."""
    files, Ts, _ = SETS[B]
    out = []
    for pat, T in zip(files, Ts):
        for f in sorted(glob.glob(pat)):
            a, rho = re.search(r"a([0-9.]+)_rho([0-9]+)_rep", f).groups()
            d = np.genfromtxt(f, delimiter=",", names=True)
            t = d["tfail"][np.argsort(d["rep"])]
            out.append((f.rsplit("/", 1)[0], float(rho), float(a), T, t))
    return out


def counts(t, T, t0):
    cens = t < 0
    tt = np.where(cens, T, t)
    early = ((~cens) & (t < t0)).sum()
    late = ((~cens) & (t >= t0)).sum()
    expo = (tt[tt >= t0] - t0).sum()
    return early, late, expo


def ratio(n, e):
    N, E = n.sum(), e.sum()
    f = N / E
    lo = chi2.ppf(0.025, 2 * N) / 2 / E
    hi = chi2.ppf(0.975, 2 * N + 2) / 2 / E
    return f, lo, hi


def fit_p(rho, mu, n, E, a, p=None):
    """Poisson ML of ln r = c0 + c1 ln rho + a ln mu - b rho mu^p; p free if None.  Returns (p, -loglik)."""
    lr0 = a * np.log(mu)

    def nll(x, pp):
        c0, c1, lb = x
        lr = c0 + c1 * np.log(rho) + lr0 - np.exp(lb) * rho * mu**pp
        lam = np.exp(lr) * E
        return -(n * np.log(np.maximum(lam, 1e-300)) - lam).sum()

    def prof(pp):
        best = None
        for start in ([-5.0, 0.0, np.log(0.3)], [-3.0, 0.3, np.log(0.1)], [-7.0, -0.3, np.log(1.0)]):
            s = minimize(nll, start, args=(pp,), method="Nelder-Mead",
                         options=dict(xatol=1e-7, fatol=1e-9, maxiter=20000, maxfev=40000))
            if best is None or s.fun < best.fun:
                best = s
        return best.fun

    if p is not None:
        return p, prof(p)
    s = minimize_scalar(prof, bounds=(0.8, 2.5), method="bounded", options=dict(xatol=1e-4))
    return s.x, s.fun


def profile_ci(rho, mu, n, E, a, p_hat, f_hat):
    """Endpoints where the profile negative log-likelihood exceeds its minimum by 1.92 (root finding)."""
    from scipy.optimize import brentq
    g = lambda pp: fit_p(rho, mu, n, E, a, pp)[1] - f_hat - 1.92
    lo = brentq(g, 0.8, p_hat, xtol=1e-4) if g(0.8) > 0 else 0.8
    hi = brentq(g, p_hat, 2.5, xtol=1e-4) if g(2.5) > 0 else 2.5
    return lo, hi


for B in (9, 10, 11, 12):
    S = read_sets(B)
    fold = SETS[B][2]
    m = model(B, table="s0branch_b{B}.txt")      # the adopted predictor (predictor_audit.py, 'adopted')
    sel = [counts(t, T, 50.0)[0] <= 19 and counts(t, T, 50.0)[2] > 0 for (_, _, _, T, t) in S]
    S = [s for s, k in zip(S, sel) if k]
    rho = np.array([s[1] for s in S])
    mu = np.array([s[2] - fold for s in S])
    lr = np.array([ln_rate(x, R, m, ql=-0.5) for x, R in zip(mu, rho)])
    near, far = rho >= 1e4, rho <= 4e3
    print(f"beta {B}: {len(S)} ensembles (selected at t0 = 50), mu {mu.min():.5f}-{mu.max():.5f}")

    # 1. window start and exclusion rule
    for t0 in (25.0, 50.0, 100.0, 200.0):
        c = np.array([counts(t, T, t0) for (_, _, _, T, t) in S])
        n, E = c[:, 1], c[:, 2]
        e = np.exp(lr) * E
        txt = f"  t0 {t0:5.0f}: near {ratio(n[near], e[near])[0]:.3f} [{ratio(n[near], e[near])[1]:.3f}, " \
              f"{ratio(n[near], e[near])[2]:.3f}] (n {int(n[near].sum())})"
        if far.any():
            r = ratio(n[far], e[far])
            txt += f"  far {r[0]:.3f} [{r[1]:.3f}, {r[2]:.3f}] (n {int(n[far].sum())})"
        print(txt)
    S_all = read_sets(B)
    for limit in (9, 19, 39, None):
        rows = []
        for (_, R, al, T, t) in S_all:
            early, late, expo = counts(t, T, 50.0)
            if expo > 0 and (limit is None or early <= limit):
                rows.append((R, al - fold, late, expo))
        D = np.array(rows)
        lrD = np.array([ln_rate(x, R, m, ql=-0.5) for R, x in zip(D[:, 0], D[:, 1])])
        e = np.exp(lrD) * D[:, 3]
        k1, k2 = D[:, 0] >= 1e4, D[:, 0] <= 4e3
        r1 = ratio(D[k1, 2], e[k1])
        txt = f"  early <= {str(limit):4s}: {len(D)} ensembles, near {r1[0]:.3f} [{r1[1]:.3f}, {r1[2]:.3f}]"
        if k2.any():
            r2 = ratio(D[k2, 2], e[k2])
            txt += f"  far {r2[0]:.3f} [{r2[1]:.3f}, {r2[2]:.3f}]"
        print(txt)

    # 2. exponent by Poisson ML, all ensembles of the beta (zero-failure ensembles included)
    c = np.array([counts(t, T, 50.0) for (_, _, _, T, t) in S])
    n, E = c[:, 1], c[:, 2]
    for a in (0.0, 0.5):
        p_hat, f_hat = fit_p(rho, mu, n, E, a)
        lo, hi = profile_ci(rho, mu, n, E, a, p_hat, f_hat)
        shifted = []
        for dmu in (-2e-5, 2e-5):
            shifted.append(fit_p(rho, mu + dmu, n, E, a)[0])
        print(f"  exponent (prefactor mu^{a}): p = {p_hat:.3f} [{lo:.3f}, {hi:.3f}], "
              f"{int((n == 0).sum())} zero-failure ensembles; fold +2e-5: {shifted[0]:.3f}, -2e-5: {shifted[1]:.3f}")

    # 3. bootstrap over trajectory indices, jointly over all ensembles of this beta with the same number of
    # trajectories: trajectory j of a run with seed s uses the stream of (s, j), and several scans share a seed
    # (e.g. seed 1 in binscan2 and longT), so resampling the index jointly keeps every such dependence
    groups = {}
    for i, s in enumerate(S):
        groups.setdefault(len(s[4]), []).append(i)
    ps, rn, rf = [], [], []
    for _ in range(NBOOT):
        nb = np.zeros(len(S))
        Eb = np.zeros(len(S))
        for nrep, idx in groups.items():
            j = RNG.integers(0, nrep, nrep)
            for i in idx:
                _, _, _, T, t = S[i]
                _, nb[i], Eb[i] = counts(t[j], T, 50.0)
        ps.append(fit_p(rho, mu, nb, Eb, 0.5)[0])
        e = np.exp(lr) * Eb
        rn.append(nb[near].sum() / e[near].sum())
        if far.any():
            rf.append(nb[far].sum() / e[far].sum())
    q = lambda x: np.percentile(x, [2.5, 97.5])
    txt = f"  bootstrap ({NBOOT}): p {np.median(ps):.3f} [{q(ps)[0]:.3f}, {q(ps)[1]:.3f}]; near ratio " \
          f"[{q(rn)[0]:.3f}, {q(rn)[1]:.3f}]"
    if rf:
        txt += f"; far ratio [{q(rf)[0]:.3f}, {q(rf)[1]:.3f}]"
    print(txt, flush=True)
