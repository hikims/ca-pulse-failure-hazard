"""Constant-hazard check of the late failures (MATCOM manuscript, Section 6.1).
For every binomial-scheme point (beta 9-12, same inclusion rule as the comparison: early <= 19) the late failures are
split into the windows [50, 525) and [525, 1000) with their exposures. Under a constant hazard r_i the number in the
second window, given the total N_i, is binomial with p_i = e2_i / (e1_i + e2_i); a common ratio theta = hazard in the
second window / hazard in the first gives p_i = theta e2_i / (e1_i + theta e2_i). The script prints the maximum
likelihood theta with its 95 % profile interval. (Pooling the rates over points instead is wrong: points with a high
hazard are depleted before the second window.)
usage: python3 hazard_constancy.py"""
import glob

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from recompute_existing import SETS

rows = []
for B in (9, 10, 11, 12):
    files, Ts, fold = SETS[B]
    for pat, T in zip(files, Ts):
        for f in glob.glob(pat):
            t = np.genfromtxt(f, delimiter=",", names=True)["tfail"]
            cens = t < 0
            tt = np.where(cens, T, t)
            if ((~cens) & (t < 50)).sum() > 19:
                continue
            w1 = ((~cens) & (t >= 50) & (t < 525)).sum()
            w2 = ((~cens) & (t >= 525) & (t < 1000)).sum()
            x1 = (np.clip(tt, 50, 525) - 50).sum()
            x2 = (np.clip(tt, 525, 1000) - 525).sum()
            if w1 + w2 >= 10 and x2 > 0:
                rows.append((w1, w2, x1, x2))
n1, n2, e1, e2 = np.array(rows, float).T


def loglik(theta):
    p = theta * e2 / (e1 + theta * e2)
    return np.sum(n2 * np.log(p) + n1 * np.log(1 - p))


th = minimize_scalar(lambda x: -loglik(x), bounds=(0.2, 5.0), method="bounded").x
lo = brentq(lambda x: loglik(th) - loglik(x) - 1.92, 0.2, th)
hi = brentq(lambda x: loglik(th) - loglik(x) - 1.92, th, 5.0)
print(f"{len(n1)} points, {int((n1 + n2).sum())} late failures ({int(n2.sum())} in the second window); "
      f"hazard ratio [525,1000) / [50,525) = {th:.3f} [{lo:.3f}, {hi:.3f}]")
