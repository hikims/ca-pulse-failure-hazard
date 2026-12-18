"""Second model (Atri et al. 1993): analysis of the 20 noisy ensembles by the rules fixed beforehand
(records/ATRI_ANALYSIS_RULES.txt) against the predictions fixed beforehand (records/ATRI_PREDICTIONS.txt, derived
table with the constant-S closure in records/ATRI_PRED_TABLE.txt).

  1. per point: early failures, late failures n and exposure E after t0 = 50 s (T = 1500 s), rate n / E with exact
     Poisson limits, ratio to the prediction;
  2. pooled ratios near (rho >= 1e4) and far (rho <= 4e3) with 95 % profile-likelihood intervals; success criterion;
  3. constant hazard: common ratio theta of the hazards in [775, 1500) and [50, 775) (as hazard_constancy.py);
  4. exponent: Poisson maximum-likelihood fit of ln r = c0 + c1 ln rho - b rho mu^p over all points, profile in p
     (descriptive only, as in the paper's Section on the 3/2 law).

usage: python3 atri_analyse.py -> audit/atri_analyse.txt (rep files in ../../stochastic/spde/results/atri)
"""
import glob
import re

import numpy as np
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.stats import chi2

from recompute_existing import prof_ci

T0, T = 50.0, 1500.0
pred = {}
for ln in open("../../records/ATRI_PRED_TABLE.txt"):
    if ln.startswith("#"):
        continue
    rho, mu, a, rp, rc, kind = ln.split()
    pred[(int(rho), a)] = (float(mu), float(rp), float(rc), kind)

rows, win = [], []
for f in sorted(glob.glob("../../stochastic/spde/results/atri/*_rep.csv")):
    a, rho = re.search(r"a([0-9.]+)_rho([0-9]+)_rep", f).groups()
    t = np.genfromtxt(f, delimiter=",", names=True)["tfail"]
    cens = t < 0
    tt = np.where(cens, T, t)
    early = int(((~cens) & (t < T0)).sum())
    late = int(((~cens) & (t >= T0)).sum())
    expo = (np.clip(tt, T0, T) - T0).sum()
    mu, rp, rc, kind = pred[(int(rho), a)]
    lo = chi2.ppf(0.025, 2 * late) / 2 / expo if late > 0 else 0.0
    hi = chi2.ppf(0.975, 2 * late + 2) / 2 / expo
    rows.append((int(rho), mu, rp, rc, kind, early, late, expo, late / expo, lo, hi))
    tm = 0.5 * (T0 + T)
    w1 = ((~cens) & (t >= T0) & (t < tm)).sum()
    w2 = ((~cens) & (t >= tm) & (t < T)).sum()
    x1 = (np.clip(tt, T0, tm) - T0).sum()
    x2 = (np.clip(tt, tm, T) - tm).sum()
    if early <= 19 and w1 + w2 >= 10 and x2 > 0:
        win.append((w1, w2, x1, x2))

out = [f"{len(rows)} ensembles read"]
out.append("rho mu r_pred r_const early n E r_sim [95 %] r_sim/r_pred")
for r in sorted(rows, key=lambda r: (r[0], r[1])):
    rho, mu, rp, rc, kind, early, late, expo, rs, lo, hi = r
    flag = "  EXCLUDED (early > 19)" if early > 19 else ""
    out.append(f"{rho:7d} {mu:.6f} {rp:.3e} {rc:.3e} {early:3d} {late:4d} {expo:9.0f} {rs:.3e} [{lo:.2e}, {hi:.2e}] "
               f"{rs / rp:.3f}{flag}")
use = [r for r in rows if r[5] <= 19]
for grp in ("near", "far"):
    k = [r for r in use if r[4] == grp]
    if not k:
        continue
    n = np.array([r[6] for r in k])
    e = np.array([r[7] * r[2] for r in k])
    f, lo, hi = prof_ci(n, e)
    ec = np.array([r[7] * r[3] for r in k])
    fc, loc, hic = prof_ci(n, ec)
    line = (f"{grp}: {len(k)} points, n = {n.sum()}, pooled ratio {f:.3f} [{lo:.3f}, {hi:.3f}]; with constant S_eff "
            f"{fc:.3f} [{loc:.3f}, {hic:.3f}]")
    if grp == "near":
        ok = 0.90 <= f <= 1.10 and (lo - 0.05 <= 1.0 <= hi + 0.05)
        line += f"; criterion {'MET' if ok else 'NOT MET'}"
    out.append(line)
for rho in sorted({r[0] for r in use}):
    k = [r for r in use if r[0] == rho]
    f, lo, hi = prof_ci(np.array([r[6] for r in k]), np.array([r[7] * r[2] for r in k]))
    out.append(f"  rho {rho}: pooled ratio {f:.3f} [{lo:.3f}, {hi:.3f}], n = {sum(r[6] for r in k)}")

# 3. constant hazard
if win:
    n1, n2, e1, e2 = np.array(win, float).T

    def ll(th):
        p = th * e2 / (e1 + th * e2)
        return np.sum(n2 * np.log(p) + n1 * np.log(1 - p))

    th = minimize_scalar(lambda x: -ll(x), bounds=(0.2, 5.0), method="bounded").x
    lo = brentq(lambda x: ll(th) - ll(x) - 1.92, 0.2, th)
    hi = brentq(lambda x: ll(th) - ll(x) - 1.92, th, 5.0)
    out.append(f"constant hazard: {len(n1)} ensembles, {int((n1 + n2).sum())} late failures; hazard ratio "
               f"[775,1500) / [50,775) = {th:.3f} [{lo:.3f}, {hi:.3f}]")

# 4. exponent (Poisson ML, all included points, also those without late failures)
R = np.array([(r[0], r[1], r[6], r[7]) for r in use], float)


def negll(par, p):
    c0, c1, b = par
    lr = c0 + c1 * np.log(R[:, 0]) - b * R[:, 0] * R[:, 1]**p
    return -np.sum(R[:, 2] * lr - np.exp(lr) * R[:, 3])


def prof(p):
    best = None
    for b0 in (1.0, 3.0, 10.0):
        res = minimize(negll, [-5.0, 0.0, b0], args=(p,), method="Nelder-Mead",
                       options={"maxiter": 20000, "xatol": 1e-8, "fatol": 1e-8})
        if best is None or res.fun < best.fun:
            best = res
    return best.fun, best.x


ps = np.linspace(1.2, 1.8, 61)
vals = np.array([prof(p)[0] for p in ps])
i = np.argmin(vals)
pf = minimize_scalar(lambda p: prof(p)[0], bounds=(ps[max(i - 2, 0)], ps[min(i + 2, len(ps) - 1)]),
                     method="bounded").x
vmin, par = prof(pf)
inside = ps[vals - vmin <= 1.92]
out.append(f"exponent (Poisson ML, {len(R)} points): p = {pf:.3f} [{inside.min():.2f}, {inside.max():.2f}]; "
           f"b = {par[2]:.3f} (K = {2.703:.3f} for comparison)")
print("\n".join(out))
open("audit/atri_analyse.txt", "w").write(__doc__ + "\n" + "\n".join(out) + "\n")
