"""extra rho = 1e3 points (the remaining 0.8-0.9 at large mu): 6 mu per beta, predicted rates 1.5e-3 ... 6e-5
from the white normal form with K from the translation-normalised fold S (s0q_b*.log).  seed = 2 (new noise).
Output: stochastic/spde/rho1k_jobs.txt  (beta cstar rho alpha mu predicted_rate)."""
import numpy as np
from normal_form import mu_for_rate

S_FOLD = {9: 3.431, 10: 3.841, 12: 4.664}
PARS = {9: dict(g=0.73455, kap=1.9601, fold=12.79553, cs=1.2137, delta=0.0),
        10: dict(g=0.742, kap=2.0234, fold=14.08680, cs=1.245, delta=0.8),
        12: dict(g=0.69968, kap=2.1480, fold=16.64373, cs=1.3004, delta=0.0)}
RHO = 1000
with open('../../stochastic/spde/rho1k_jobs.txt', 'w') as f:
    for B, p in PARS.items():
        K = 8 * p['g'] / (3 * S_FOLD[B] * np.sqrt(p['kap']))
        for r in (1.5e-3, 8e-4, 4e-4, 2e-4, 1e-4, 6e-5):
            mu = mu_for_rate(r, RHO, K, p['g'], p['kap'])
            a = p['fold'] + p['delta'] / RHO + mu
            f.write(f"{B} {p['cs']} {RHO} {a:.6f} {mu:.5f} {r}\n")
print(open('../../stochastic/spde/rho1k_jobs.txt').read())
