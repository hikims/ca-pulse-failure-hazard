"""Recomputations from stored results (no new SPDE runs):
 (a) fold coefficient g: interpolated -lambda1/alpha_b' at q = 0 (fixed rule) vs local expansion
     g_loc = -lambda1'(0) / alpha_b''(0) (linear fit of lambda1 and quadratic fit of the branch over |q| < 0.06);
 (b) profile-likelihood 95 % interval of the common multiplier f (log L = sum n log(f h E) - f h E);
 (c) near-fold (rho >= 1e4) ratios per beta for: fixed rule; g_loc; beta 12 with the free-A fold 16.6437217;
 (d) integrity: points, files, trajectories per file, failures, exclusions (early > 19).
beta 11 = held-out set: its fixed-rule number is the frozen test; other variants are post-test sensitivity only."""
import glob, re, numpy as np
from scipy.optimize import brentq
from sq_mfpt import PAR, T0
from frozen_compare import tables, branch
from hazard import ln_hazard as _lnh
from highorder_mfpt import ln_rate_ho


def lnh(m, R, g, d, s):
    lm = ln_rate_ho(m, R, g, d, s)
    return lm if lm < -20 else _lnh(m, R, g, d, s)


SETS = {9: ([*PAR[9]['files'], '../../stochastic/spde/results/rho1k_b9/*_rep.csv'], [1000.0, 1500.0], PAR[9]['fold']),
        10: ([*PAR[10]['files'], '../../stochastic/spde/results/rho1k_b10/*_rep.csv'], [*PAR[10]['T'], 1500.0], PAR[10]['fold']),
        12: ([*PAR[12]['files'], '../../stochastic/spde/results/rho1k_b12/*_rep.csv'], [1000.0, 1500.0], PAR[12]['fold']),
        11: (['../../stochastic/spde/results/blind_b11/*_rep.csv'], [1500.0], 15.369185)}


def load(B, fold, audit=False):
    files, Ts, _ = SETS[B]
    rows, nfile, ntraj, excl = [], 0, set(), 0
    for pat, T in zip(files, Ts):
        for f in sorted(glob.glob(pat)):
            a, rho = re.search(r'a([0-9.]+)_rho([0-9]+)_rep', f).groups()
            t = np.genfromtxt(f, delimiter=',', names=True)['tfail']
            nfile += 1; ntraj.add(len(t))
            cens = t < 0
            tt = np.where(cens, T, t)
            early = ((~cens) & (t < T0)).sum()
            late = ((~cens) & (t >= T0)).sum()
            expo = (tt[tt >= T0] - T0).sum()
            if early <= 19 and expo > 0:
                rows.append((float(rho), float(a) - fold, late, expo))
            else:
                excl += 1
    if audit:
        print(f"  audit beta={B}: {nfile} files, trajectories per file {sorted(ntraj)}, kept {len(rows)}, excluded (early > 19) {excl}")
    return np.array(rows)


def prof_ci(n, e):
    N, E = n.sum(), e.sum()
    f = N / E
    ll = lambda x: N * np.log(x) - x * E
    lo = brentq(lambda x: ll(f) - ll(x) - 1.92, 1e-6, f) if N > 0 else 0.0
    hi = brentq(lambda x: ll(f) - ll(x) - 1.92, f, 10 * f + 10)
    return f, lo, hi


if __name__ == '__main__':
    for B in (9, 10, 11, 12):
        tb = tables(B); qb, dab = branch(B)
        g_int = np.interp(0.0, tb[:, 0], tb[:, 3])
        k = np.abs(tb[:, 0]) < 0.06
        lam_slope = np.polyfit(tb[k, 0], tb[k, 1], 1)[0]
        kb = np.abs(qb) < 0.06
        kap = np.polyfit(qb[kb], dab[kb], 2)[0]
        g_loc = -lam_slope / (2 * kap)
        sf = lambda y: np.interp(y, tb[:, 0], tb[:, 4]); dr = lambda y: np.interp(y, qb, dab)
        print(f"\nbeta={B}: g fixed rule {g_int:.5f}, g local expansion {g_loc:.5f} (lambda1'(0) {lam_slope:.4f}, kappa {kap:.4f})")
        variants = [('fixed rule', g_int, SETS[B][2]), ('g local', g_loc, SETS[B][2])]
        if B == 12:
            variants.append(('fold 16.6437217', g_int, 16.6437217))
        for name, g, fold in variants:
            D = load(B, fold, audit=(name == 'fixed rule'))
            near = D[D[:, 0] >= 1e4]
            rho, mu, n, E = near.T
            h = np.array([np.exp(lnh(m, R, g, dr, sf)) for m, R in zip(mu, rho)])
            e = h * E
            f, lo, hi = prof_ci(n, e)
            dev = 2 * np.sum(np.where(n > 0, n * np.log(np.maximum(n, 1) / e), 0) - (n - e))
            tag = ' (frozen held-out test)' if (B == 11 and name == 'fixed rule') else (' (post-test sensitivity)' if B == 11 else '')
            print(f"  {name:16s} near-fold: {len(n)} pts, n={n.sum():.0f}, ratio {f:.4f} profile-CI [{lo:.3f}-{hi:.3f}], deviance {dev:.1f}{tag}")
