"""Fixed-rule SPDE/model by rho (near-fold rho >= 1e4), pooled over beta 9-12 and over all batches
(original runs, rho1k, conv_* at their own folds, blind_b11 + replicates).  Profile-likelihood 95 % intervals."""
import glob, numpy as np
from recompute_existing import load, lnh, prof_ci, SETS
from replicate_analyse import pooled, FOLDS
from frozen_compare import tables, branch

R = '../../stochastic/spde/results/'
acc = {}
for B in (9, 10, 11, 12):
    tb = tables(B); qb, dab = branch(B)
    g = np.interp(0.0, tb[:, 0], tb[:, 3])
    sf = lambda y, tb=tb: np.interp(y, tb[:, 0], tb[:, 4]); dr = lambda y, qb=qb, dab=dab: np.interp(y, qb, dab)
    sets = []
    if B == 11:
        sets.append(pooled([R + 'blind_b11'] + sorted(glob.glob(R + 'blind_b11_s*')), 15.369185))
    else:
        sets.append(load(B, SETS[B][2]))
    if B == 10:
        for name, fold in FOLDS.items():
            sets.append(pooled([R + f'conv_{name}'] + sorted(glob.glob(R + f'conv_{name}_s*')), fold))
    for D in sets:
        for rho, mu, n, E in D:
            if rho < 1e4:
                continue
            h = np.exp(lnh(mu, rho, g, dr, sf))
            a = acc.setdefault((B, rho), [0.0, 0.0, []]); a[0] += n; a[1] += h * E; a[2].append(mu)
print(f"{'beta':>4s} {'rho':>7s} {'mu range':>17s} {'n':>5s}  ratio [95%]")
tot = {}
for (B, rho), (n, e, mus) in sorted(acc.items()):
    f, lo, hi = prof_ci(n, e)
    t = tot.setdefault(rho, [0.0, 0.0]); t[0] += n; t[1] += e
    print(f"{B:4d} {rho:7.0f} {min(mus):.4f}-{max(mus):.4f} {n:5.0f}  {f:.3f} [{lo:.3f}-{hi:.3f}]")
for rho, (n, e) in sorted(tot.items()):
    f, lo, hi = prof_ci(n, e)
    print(f" all {rho:7.0f} {'':17s} {n:5.0f}  {f:.3f} [{lo:.3f}-{hi:.3f}]")
