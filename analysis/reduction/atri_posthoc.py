"""Second model (Atri et al. 1993): POST-HOC variants of the predictor, computed AFTER the noisy ensembles were analysed
(audit/atri_analyse.txt). Not part of the predictions fixed in advance; they only probe which ingredient could explain
the deviations. Variants:
  gq   : drift g(q) (mu - Delta alpha_b(q)) with the computed g(q) (eq. g of the paper) instead of g(0)
  gq_S0: as gq, with S_eff held at S_eff(0)
For each variant: ratio to the fixed prediction at every point, and pooled ratios simulated / variant by rho.
usage: python3 atri_posthoc.py -> audit/atri_posthoc.txt"""
import glob
import re

import numpy as np

from atri_predict import ALPHA_SIM, DRIFT, G0, QA, SEFF, TOP, ln_rate, q_fast
from hazard import ln_hazard
from recompute_existing import prof_ci

tb = np.loadtxt("s0branch_atri.txt", usecols=(1, 2, 3, 4, 5))
tb = tb[np.argsort(tb[:, 0])]
GQ = lambda y: np.interp(y, tb[:, 0], tb[:, 3])
S0 = float(SEFF(np.array([0.0]))[0])


def ln_variant(mu, rho, sfun):
    # b(q) = g(q) (mu - Delta alpha_b(q)) written as 1 * (mu - drift2(q)) for ln_hazard with g = 1
    drift2 = lambda y: mu - GQ(y) * (mu - DRIFT(y))
    t = TOP + q_fast(mu) - np.sqrt(mu / 2.0)
    return ln_hazard(mu, rho, 1.0, drift2, sfun, top=t, ql=QA)


T0, T = 50.0, 1500.0
rows = []
for f in sorted(glob.glob("../../stochastic/spde/results/atri/*_rep.csv")):
    a, rho = re.search(r"a([0-9.]+)_rho([0-9]+)_rep", f).groups()
    t = np.genfromtxt(f, delimiter=",", names=True)["tfail"]
    cens = t < 0
    tt = np.where(cens, T, t)
    late = int(((~cens) & (t >= T0)).sum())
    expo = (np.clip(tt, T0, T) - T0).sum()
    mu, rho = float(a) - ALPHA_SIM, int(rho)
    r0 = np.exp(ln_rate(mu, rho))
    r1 = np.exp(ln_variant(mu, rho, SEFF))
    r2 = np.exp(ln_variant(mu, rho, lambda y: S0 + 0 * y))
    rows.append((rho, mu, late, expo, r0, r1, r2))
out = ["rho mu n r_fixed r_gq/r_fixed r_gqS0/r_fixed sim/r_fixed sim/r_gq"]
for r in sorted(rows):
    rho, mu, n, e, r0, r1, r2 = r
    out.append(f"{rho:7d} {mu:.6f} {n:4d} {r0:.3e} {r1 / r0:6.3f} {r2 / r0:6.3f} {n / e / r0:6.3f} {n / e / r1:6.3f}")
for name, k in (("fixed", 4), ("gq", 5), ("gq_S0", 6)):
    out.append(f"variant {name}:")
    for grp, sel in (("near", lambda r: r[0] >= 10000), ("far", lambda r: r[0] < 10000)):
        R = [r for r in rows if sel(r)]
        f, lo, hi = prof_ci(np.array([r[2] for r in R]), np.array([r[3] * r[k] for r in R]))
        out.append(f"  {grp}: pooled ratio {f:.3f} [{lo:.3f}, {hi:.3f}]")
    for rho in sorted({r[0] for r in rows}):
        R = [r for r in rows if r[0] == rho]
        f, lo, hi = prof_ci(np.array([r[2] for r in R]), np.array([r[3] * r[k] for r in R]))
        out.append(f"    rho {rho}: {f:.3f} [{lo:.3f}, {hi:.3f}]")
print("\n".join(out))
open("audit/atri_posthoc.txt", "w").write(__doc__ + "\n" + "\n".join(out) + "\n")

# fit with the exponent fixed at 3/2 (POST HOC; the fixed rules asked only for the free-exponent fit):
# ln r = c0 + c1 ln rho - b rho mu^(3/2), Poisson maximum likelihood, profile 95 % interval for b
from scipy.optimize import minimize as _min
from scipy.stats import chi2 as _chi2

R_ = np.array([r[0] for r in rows], float)
M_ = np.array([r[1] for r in rows])
N_ = np.array([r[2] for r in rows], float)
E_ = np.array([r[3] for r in rows])


def _nll(c0, c1, b):
    lam = np.exp(c0 + c1 * np.log(R_) - b * R_ * M_**1.5) * E_
    return -np.sum(N_ * np.log(lam) - lam)


def _prof(b):
    return _min(lambda c: _nll(c[0], c[1], b), [-2.0, 0.0], method="Nelder-Mead",
                options=dict(xatol=1e-9, fatol=1e-10, maxiter=20000)).fun


bs = np.linspace(1.5, 4.0, 501)
pr = np.array([_prof(b) for b in bs])
ok = bs[pr <= pr.min() + _chi2.ppf(0.95, 1) / 2]
line = (f"fit with p = 3/2 fixed: b = {bs[np.argmin(pr)]:.3f} [{ok.min():.3f}, {ok.max():.3f}] "
        f"(K = 2.703 from the deterministic computations)")
print(line)
open("audit/atri_posthoc.txt", "a").write(line + "\n")
