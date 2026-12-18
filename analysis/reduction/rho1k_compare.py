"""rho = 1e3 check: old points + new seed-2 points (results/rho1k_b*, Tmax 1500) against the no-fit white normal
form with the translation-normalised S(q) and the Newton-branch drift (as sq_norm_beta.py).
Prints per point observed/expected counts, pooled ratio with a Poisson 95 % interval, separately old / new / all,
and the slope of ln(ratio) against mu (a large-mu trend would point to the 1-D reduction itself)."""
import numpy as np
from scipy.stats import chi2
from sq_mfpt import PAR
from bias_check import load_all
from highorder_mfpt import ln_rate_ho

G = {9: 0.73455, 10: 0.742, 12: 0.69968}


def model(B, p):
    br = np.genfromtxt(f'../../deterministic/continuation/results/beta{B}/branch_dx=0.05_L=300.csv', delimiter=',', names=True)
    o = np.argsort(br['c']); cb, ab = br['c'][o], br['alpha'][o]
    k = np.argmin(ab); cf = np.polyfit(cb[k - 10:k + 11], ab[k - 10:k + 11], 2); cmin = -cf[1] / (2 * cf[0])
    qb, dab = cb - cmin, ab - np.polyval(cf, cmin)
    d = np.array([[float(l.split()[0][2:]), float(l.split()[7])] for l in open(f's0q_b{B}.log')])
    sf = lambda y: np.interp(y, d[:, 0], d[:, 1])
    dr = lambda y: np.interp(y, qb, dab)
    return lambda m, R: np.exp(ln_rate_ho(m, R, G[B], dr, sf))


def ci(n, e):
    lo = chi2.ppf(0.025, 2 * n) / 2 if n > 0 else 0.0
    hi = chi2.ppf(0.975, 2 * n + 2) / 2
    return lo / e, hi / e


for B, p in PAR.items():
    rate = model(B, p)
    sets = {}
    old = dict(p); D = load_all(old); sets['old'] = D[D[:, 0] == 1000]
    new = dict(p); new['files'] = [f'../../stochastic/spde/results/rho1k_b{B}/*_rep.csv']; new['T'] = [1500.0]
    sets['new'] = load_all(new)
    sets['all'] = np.vstack([sets['old'], sets['new']])
    print(f"\nbeta={B}")
    for name in ('old', 'new'):
        for rho, mu, n, E in sets[name][np.argsort(sets[name][:, 1])]:
            e = rate(mu, rho) * E
            print(f"  {name} mu={mu:.4f} n={n:4.0f} exp={e:7.1f} obs/exp={n / e:.2f}")
    for name, S in sets.items():
        rho, mu, n, E = S.T
        e = np.array([rate(m, R) for m, R in zip(mu, rho)]) * E
        lo, hi = ci(n.sum(), e.sum())
        ok = n >= 3
        sl = np.polyfit(mu[ok], np.log(n[ok] / e[ok]), 1, w=np.sqrt(n[ok]))[0] if ok.sum() > 2 else np.nan
        print(f"  {name:3s}: {len(S):2d} pts, n={n.sum():5.0f}, pooled obs/exp {n.sum() / e.sum():.3f} "
              f"[95% {lo:.2f}-{hi:.2f}], slope d ln(ratio)/d mu {sl:+.1f}")
