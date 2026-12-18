"""rate convergence (run_conv.sh): beta = 10, two near-fold points, four configurations each referenced to its own
fine-grid fold (foldgen.py).  Pooled late-failure ratio SPDE / fixed-rule model (frozen_compare.py) and ratio to base.
usage: python3 conv_analyse.py   (folds in CONV_FOLDS below, filled from foldgen.py output)"""
import numpy as np
from scipy.stats import chi2
from bias_check import load_all
from frozen_compare import tables, branch
from hazard import ln_hazard

CONV_FOLDS = {'base': 14.086803}          # others added after foldgen.py
import json, os
if os.path.exists('conv_folds.json'):
    CONV_FOLDS.update(json.load(open('conv_folds.json')))
B = 10
tb = tables(B); qb, dab = branch(B)
g0 = np.interp(0.0, tb[:, 0], tb[:, 3])
sf = lambda y: np.interp(y, tb[:, 0], tb[:, 4]); dr = lambda y: np.interp(y, qb, dab)
base = {}
for name in ('base', 'dt', 'dx', 'L'):
    if name not in CONV_FOLDS:
        continue
    p = dict(files=[f'../../stochastic/spde/results/conv_{name}/*_rep.csv'], T=[1500.0], fold=CONV_FOLDS[name], delta=0.0)
    D = load_all(p)
    if len(D) == 0:
        print(f"{name}: no data yet"); continue
    for rho, mu, n, E in D[np.argsort(-D[:, 0])]:
        h = np.exp(ln_hazard(mu, rho, g0, dr, sf))
        lo, hi = chi2.ppf(0.025, 2 * n) / 2 / (h * E), chi2.ppf(0.975, 2 * n + 2) / 2 / (h * E)
        r = n / (h * E)
        if name == 'base':
            base[rho] = (n, E)
        rel = ''
        if rho in base and name != 'base':
            nb, Eb = base[rho]
            rel = f" | rate / base rate {(n / E) / (nb / Eb):.3f} (1 sigma {np.sqrt(1 / n + 1 / nb):.3f})"
        print(f"{name:4s} fold={CONV_FOLDS[name]:.6f} rho={rho:7.0f} mu={mu:.6f} n={n:4.0f} rate={n / E:.3e} "
              f"model={h:.3e} SPDE/model={r:.3f} [{lo:.2f}-{hi:.2f}]{rel}")
