"""One fixed rule for all beta (step 1 of the numerical check plan):
  g      = g(q) = -lambda1/alpha_b' at the fold (s0branch_b*.txt, interpolated to q = 0)
  drift  = exact Newton branch alpha_b(q) - alpha_fold (branch fold at q = 0)
  noise  = S_eff(q) from s0branch_b*.txt over q in [-0.50, +0.67] (held constant only beyond; the tables were
           extended from [-0.30, +0.28] on 2026-12-17 by s0_audit.py, old tables in s0branch_b*_v1.txt)
  delta  = 0 for every beta (no O(1/rho) fold shift)
  rate   = principal decay rate of the 1-D generator (hazard.py), not 1/MFPT
  data   = every SPDE point passing early <= 19 (all scans + the rho = 1e3 seed-2 runs), t0 = 50
Then one change at a time (sensitivity, not selection)."""
import numpy as np
from scipy.stats import chi2
from sq_mfpt import PAR
from bias_check import load_all
from hazard import ln_hazard
from highorder_mfpt import ln_rate_ho


def tables(B):
    d = np.loadtxt(f's0branch_b{B}.txt', usecols=(1, 2, 3, 4, 5))
    o = np.argsort(d[:, 0])
    return d[o]


def branch(B):
    br = np.genfromtxt(f'../../deterministic/continuation/results/beta{B}/branch_dx=0.05_L=300.csv', delimiter=',', names=True)
    o = np.argsort(br['c']); cb, ab = br['c'][o], br['alpha'][o]
    k = np.argmin(ab); cf = np.polyfit(cb[k - 10:k + 11], ab[k - 10:k + 11], 2); CF = -cf[1] / (2 * cf[0])
    return cb - CF, ab - np.polyval(cf, CF)


def data(B, delta):
    rows = []
    for files, T in ((PAR[B]['files'], PAR[B]['T']), ([f'../../stochastic/spde/results/rho1k_b{B}/*_rep.csv'], [1500.0])):
        p = dict(PAR[B]); p['files'] = files; p['T'] = T; p['delta'] = delta
        rows.append(load_all(p))
    return np.vstack(rows)


def run(B, variant):
    tb = tables(B)
    qb, dab = branch(B)
    g0 = np.interp(0.0, tb[:, 0], tb[:, 3])
    sf = lambda y: np.interp(y, tb[:, 0], tb[:, 4])
    dr = lambda y: np.interp(y, qb, dab)
    g = g0
    delta = 0.0
    def rate(m, R, g, d, s):
        # hazard; for extremely rare points (ln rate < -20, zero failures) the inverse iteration loses precision,
        # there hazard = 1/MFPT to < 0.1 %, so use the MFPT
        lm = ln_rate_ho(m, R, g, d, s)
        if lm < -20:
            return lm
        return ln_hazard(m, R, g, d, s)
    if variant == 'delta 0.8/rho':
        delta = 0.8
    if variant == '1/MFPT':
        rate = lambda m, R, g, d, s: ln_rate_ho(m, R, g, d, s)
    if variant == 'S cut at |q|<=0.065':
        k = np.abs(tb[:, 0]) <= 0.066
        sf = lambda y, t=tb[k]: np.interp(y, t[:, 0], t[:, 4])
    if variant == 'S = S_fold const':
        s0 = sf(np.array([0.0]))[0]
        sf = lambda y, s0=s0: np.full_like(y, s0)
    if variant == 'quadratic drift':
        kap = PAR[B]['kap']; dr = lambda y, k=kap: k * y**2
    if variant == 'old g':
        g = PAR[B]['g']
    D = data(B, delta)
    rho, mu, n, E = D.T
    lam = np.array([np.exp(rate(m, R, g, dr, sf)) for m, R in zip(mu, rho)]) * E
    return g0, rho, n, lam


def ci(n, e):
    return chi2.ppf(0.025, 2 * n) / 2 / e, chi2.ppf(0.975, 2 * n + 2) / 2 / e


VARS = ['fixed rule', '1/MFPT', 'delta 0.8/rho', 'S cut at |q|<=0.065', 'S = S_fold const', 'quadratic drift', 'old g']
if __name__ == '__main__':
    for B in (9, 10, 12):
        print(f"\nbeta={B}")
        for v in VARS:
            g0, rho, n, lam = run(B, v)
            lo, hi = ci(n.sum(), lam.sum())
            per = " ".join(f"{n[rho == R].sum() / lam[rho == R].sum():.2f}" for R in np.unique(rho))
            ok = n >= 3
            dev = 2 * np.sum(np.where(n > 0, n * np.log(np.maximum(n, 1) / lam), 0) - (n - lam))
            print(f"  {v:22s} g={g0 if v != 'old g' else PAR[B]['g']:.4f} total {n.sum() / lam.sum():.3f} [{lo:.2f}-{hi:.2f}] "
                  f"| per rho {per} | rms(ln) {np.sqrt(np.mean(np.log(n[ok] / lam[ok])**2)):.3f} | deviance {dev:.1f} / {len(n)} pts")
        print("  rho values: " + " ".join(f"{int(R)}" for R in np.unique(rho)))
