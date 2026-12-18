"""per-rho fold shift d_alpha (Poisson MLE, white S(0) model, f = 1) and, for comparison, per-rho K/K0.
Shows whether the missing piece looks like a fold shift (grows in effect with rho) or a noise-strength error."""
import numpy as np
from scipy.optimize import minimize_scalar
from sq_mfpt import PAR
from normal_form import ln_rate
from bias_check import load_all, S0

for B, p in PAR.items():
    K0 = 8 * p['g'] / (3 * S0[B] * np.sqrt(p['kap']))
    rho, mu, n, E = load_all(p).T
    print(f"\nbeta={B} (delta={p['delta']})")
    for R in np.unique(rho):
        s = (rho == R) & (n >= 3)
        if s.sum() < 2:
            continue
        def nll(da, K):
            lam = np.exp([ln_rate(m + da, R, K, p['g'], p['kap']) for m in mu[s]]) * E[s]
            return -(n[s] * np.log(lam) - lam).sum()
        d = minimize_scalar(lambda x: nll(x * 1e-5, K0), bounds=(-100, 100), method='bounded').x * 1e-5
        k = minimize_scalar(lambda x: nll(0, x * K0), bounds=(0.5, 1.5), method='bounded').x
        # curvature-based standard error of d
        h = 1e-6
        c = (nll(d + h, K0) - 2 * nll(d, K0) + nll(d - h, K0)) / h**2
        print(f"  rho={R:8.0f}: d_alpha={d:+.2e} ± {1/np.sqrt(c):.1e}   K/K0={k:.3f}   mean mu={mu[s].mean():.1e}")
