"""fixed rule (frozen_compare.py) restricted to the near-fold regime rho >= 1e4, and to rho <= 4e3."""
import numpy as np
from frozen_compare import run, ci
for B in (9, 10, 12):
    for v in ('fixed rule', 'S = S_fold const'):
        g0, rho, n, lam = run(B, v)
        for name, k in (('rho >= 1e4', rho >= 1e4), ('rho <= 4e3', rho <= 4e3)):
            lo, hi = ci(n[k].sum(), lam[k].sum())
            dev = 2 * np.sum(np.where(n[k] > 0, n[k] * np.log(np.maximum(n[k], 1) / lam[k]), 0) - (n[k] - lam[k]))
            print(f"beta={B} {v:17s} {name}: {k.sum():2d} pts, n={n[k].sum():5.0f}, ratio {n[k].sum() / lam[k].sum():.3f} [{lo:.2f}-{hi:.2f}], deviance {dev:.1f}")
