"""1-D normal form dq = g(mu - kap q^2) dt + sqrt(S/rho) dW: exact mean-first-passage rate (reflecting at +inf,
absorbing at q = -QL), as ln_rate_1d in compare.py but with g, kap passed explicitly."""
import numpy as np
from scipy.special import logsumexp
QL = 0.3


def ln_rate(mu, rho, K, g, kap):
    S = 8 * g / (3 * K * np.sqrt(kap))
    D = S / (2 * rho)
    q0 = np.sqrt(max(mu, 0) / kap)
    y = np.linspace(-QL, q0 + 12 * np.sqrt(D / (g * kap * max(q0, 1e-3))) + 0.2, 6000)
    h = y[1] - y[0]
    V = -g * (mu * y - kap * y**3 / 3)
    inner = np.logaddexp.accumulate((-V / D)[::-1])[::-1] + np.log(h)
    m = y <= q0
    ln_tau = logsumexp(V[m] / D + inner[m]) + np.log(h) - np.log(D)
    return -ln_tau


def mu_for_rate(r, rho, K, g, kap):
    """mu with predicted rate r (bisection, rate decreases with mu)."""
    lo, hi = 0.0, 0.5
    for _ in range(60):
        m = 0.5 * (lo + hi)
        if ln_rate(m, rho, K, g, kap) > np.log(r):
            lo = m
        else:
            hi = m
    return 0.5 * (lo + hi)
