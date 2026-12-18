"""POST-HOC (2026-12-18, after the second-model ensembles): does the deviation of the simulated rate from the fixed
prediction scale with the size of the escape path?  The escape path of the normal form runs between the slow and the
fast pulse, q in [-q_f, q_f] with q_f = sqrt(mu / kappa); every correction to the normal form at the fold (q-dependence
of g and S, colour of the noise, higher modes) vanishes as q_f -> 0.  For each model a Poisson maximum-likelihood fit
r_sim = r_pred exp(a q_f) (and with an intercept, exp(a0 + a q_f)) over all points; profile 95 % interval for a.
Descriptive only.  usage: python3 path_scaling.py -> audit/path_scaling.txt"""
import glob
import re

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import chi2

from atri_predict import ALPHA_SIM, ln_rate
from frozen_compare import branch, tables
from recompute_existing import SETS, lnh, load
from replicate_analyse import pooled

T0, T = 50.0, 1500.0


def first_model():
    pts = []
    for B in (9, 10, 11, 12):
        tb = tables(B)
        qb, dab = branch(B)
        sel = np.abs(qb) < 0.03
        kap = np.sum(dab[sel] * qb[sel] ** 2) / np.sum(qb[sel] ** 4)
        g = np.interp(0.0, tb[:, 0], tb[:, 3])
        drift = lambda y, qb=qb, dab=dab: np.interp(y, qb, dab)
        s_eff = lambda y, tb=tb: np.interp(y, tb[:, 0], tb[:, 4])
        # all 142 ensembles of the paper's comparison: the main sets, and at beta = 11 the seed-1 test with its six
        # replicate ensembles (seeds 2-4 at two points), as in the paper's Section "Predicted against simulated rates"
        if B == 11:
            D = pooled(["../../stochastic/spde/results/blind_b11"] + sorted(glob.glob("../../stochastic/spde/results/blind_b11_s*")),
                       15.369185)
        else:
            D = load(B, SETS[B][2])
        for rho, mu, n, E in D:
            h = np.exp(lnh(mu, rho, g, drift, s_eff))
            pts.append((B, rho, np.sqrt(mu / kap), n, E * h, kap))
    return pts


def second_model():
    pts = []
    for f in sorted(glob.glob("../../stochastic/spde/results/atri/*_rep.csv")):
        a, rho = re.search(r"a([0-9.]+)_rho([0-9]+)_rep", f).groups()
        t = np.genfromtxt(f, delimiter=",", names=True)["tfail"]
        cens = t < 0
        tt = np.where(cens, T, t)
        n = int(((~cens) & (t >= T0)).sum())
        E = (np.clip(tt, T0, T) - T0).sum()
        mu, rho = float(a) - ALPHA_SIM, int(rho)
        pts.append(("atri", rho, np.sqrt(mu / 0.4436), n, E * np.exp(ln_rate(mu, rho)), 0.4436))
    return pts


def fit(pts):
    q = np.array([p[2] for p in pts])
    n = np.array([p[3] for p in pts], float)
    e = np.array([p[4] for p in pts])
    nll1 = lambda a: -np.sum(n * a * q - e * np.exp(a * q))
    best = minimize_scalar(nll1, bounds=(-30, 30), method="bounded")
    grid = np.linspace(best.x - 8, best.x + 8, 1601)
    ok = grid[np.array([nll1(a) for a in grid]) <= best.fun + chi2.ppf(0.95, 1) / 2]
    nll2 = lambda th: -np.sum(n * (th[0] + th[1] * q) - e * np.exp(th[0] + th[1] * q))
    b2 = minimize(nll2, [0.0, best.x], method="Nelder-Mead", options=dict(xatol=1e-8, fatol=1e-10))
    return best.x, ok.min(), ok.max(), b2.x, q


def intercept_ci(pts):
    """Profile 95 % interval of the intercept a0 in ln(r_sim / r_pred) = a0 + a q_f (a profiled out), and the
    likelihood-ratio statistic for adding the intercept."""
    q = np.array([p[2] for p in pts])
    n = np.array([p[3] for p in pts], float)
    e = np.array([p[4] for p in pts])
    nll2 = lambda a0, a: -np.sum(n * (a0 + a * q) - e * np.exp(a0 + a * q))
    prof = lambda a0: minimize_scalar(lambda a: nll2(a0, a), bounds=(-30, 30), method="bounded").fun
    grid = np.linspace(-0.4, 0.4, 801)
    pr = np.array([prof(a0) for a0 in grid])
    ok = grid[pr <= pr.min() + chi2.ppf(0.95, 1) / 2]
    a1, _, _, _, _ = fit(pts)
    nll1 = -np.sum(n * a1 * q - e * np.exp(a1 * q))
    return grid[np.argmin(pr)], ok.min(), ok.max(), 2 * (nll1 - pr.min())


if __name__ == "__main__":
    out = [__doc__]
    for name, pts in (("first model (beta 9-12, 142 ensembles)", first_model()), ("second model (Atri)", second_model())):
        a, lo, hi, (a0, a1), q = fit(pts)
        c0, clo, chi, lr = intercept_ci(pts)
        out.append(f"{name}: {len(pts)} points, q_f {q.min():.3f}-{q.max():.3f}; through origin a = {a:.2f} "
                   f"[{lo:.2f}, {hi:.2f}]; with intercept a0 = {a0:+.3f} [{clo:+.3f}, {chi:+.3f}], a = {a1:.2f}; "
                   f"likelihood-ratio statistic for the intercept {lr:.2f}")
        for rho in sorted({p[1] for p in pts}):
            P = [p for p in pts if p[1] == rho]
            nn = sum(p[3] for p in P)
            ee = sum(p[4] for p in P)
            qm = np.average([p[2] for p in P], weights=[max(p[3], 1) for p in P])
            efit = sum(p[4] * np.exp(a * p[2]) for p in P) / ee     # fitted expectation of the pooled ratio
            out.append(f"    rho {rho:7.0f}: mean q_f {qm:.3f}, pooled ratio {nn / ee:.3f}, exp(a mean q_f) "
                       f"{np.exp(a * qm):.3f}, fitted pooled expectation {efit:.3f} "
                       f"(ln difference {np.log(efit) - a * qm:+.4f})")
    print("\n".join(out[1:]))
    open("audit/path_scaling.txt", "w").write("\n".join(out) + "\n")
