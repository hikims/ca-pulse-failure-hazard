"""observed / expected late-failure counts (white S(0) model, no fit) split by rho and by mu."""
import numpy as np
from sq_mfpt import PAR
from normal_form import ln_rate
from bias_check import load_all, S0

for B, p in PAR.items():
    K0 = 8 * p['g'] / (3 * S0[B] * np.sqrt(p['kap']))
    rho, mu, n, E = load_all(p).T
    lam = np.array([np.exp(ln_rate(m, R, K0, p['g'], p['kap'])) for m, R in zip(mu, rho)]) * E
    print(f"\nbeta={B}")
    for R in np.unique(rho):
        s = rho == R
        o = np.argsort(mu[s])
        print(f"  rho={R:8.0f}: {s.sum():2d} pts, n={n[s].sum():5.0f}, exp={lam[s].sum():7.1f}, obs/exp={n[s].sum()/lam[s].sum():.3f}"
              f"  mu {mu[s].min():+.1e}..{mu[s].max():+.1e}  per-point: " +
              " ".join(f"{a:.2f}" for a in (n[s] / lam[s])[o]))
