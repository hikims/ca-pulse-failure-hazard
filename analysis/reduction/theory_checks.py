"""Numerical companions of the propositions added to the paper on 2026-12-18 (MATCOM revision).
  1. positivity: the largest time step for which the reaction step keeps C >= 0 (Proposition: invariant region)
  2. order of the discrete principal eigenvalue in the grid size N_q (Proposition: discrete generator)
  3. exact first-order sensitivities of ln r to the reference fold, S_eff, g and the branch drift, by central
     differences of the full predictor, against the Kramers values of eq. (sens)
  4. numerical error budget of the predictor per point (B2): reference fold (+-2e-5), table interpolation, grid of
     the generator, position of its boundaries, and (beta = 10) the eigenvalue picked by the platform
  5. time-step expansion of the simulator's fold and the time step needed with the continued fold (B1)
usage: python3 theory_checks.py  -> audit/theory_checks.txt (about two minutes)"""
import glob

import numpy as np

from bias_check import load_all
from frozen_compare import branch, tables
from hazard import ln_hazard
from highorder_mfpt import ln_rate_ho
from recompute_existing import SETS, load


def points(B):
    """The ensembles of the error budget (ablation.py, which runs on import and is therefore not imported)."""
    D = load(B, SETS[B][2])
    if B == 11:
        dirs = sorted(glob.glob("../../stochastic/spde/results/blind_b11_s*"))
        files = [d + "/*_rep.csv" for d in dirs]
        extra = load_all(dict(files=files, T=[1500.0] * len(files), fold=SETS[11][2], delta=0.0))
        D = np.vstack([D, extra])
    return D

out = []


def say(s=""):
    print(s)
    out.append(s)


# ------------------------------------------------------------------------------------------------------------------
# 1. positivity of the explicit reaction step: C_new >= C (1 - dt (beta/(2 kS) + eta_C))
kS, etaC, etaP = 0.25, 0.001, 0.001
say("1. invariant region: largest dt with dt (beta/(2 kS) + eta_C) <= 1, and dt eta_P <= 1")
for B in (9, 10, 11, 12):
    say(f"   beta {B}: dt* = {1 / (B / (2 * kS) + etaC):.5f}   (used: 0.005)")
say(f"   P: dt <= {1 / etaP:.0f}")
say()


# ------------------------------------------------------------------------------------------------------------------
def model(B, table=None):
    tb = tables(B) if table is None else table
    qb, dab = branch(B)
    g = float(np.interp(0.0, tb[:, 0], tb[:, 3]))
    drift = lambda y, qb=qb, dab=dab: np.interp(y, qb, dab)
    seff = lambda y, tb=tb: np.interp(y, tb[:, 0], tb[:, 4])
    return g, drift, seff, tb


def lnr(mu, rho, g, drift, seff, N=4000, ql=-0.5, top=0.3):
    """The predictor of the paper: principal eigenvalue, inverse MFPT below e^-20 (recompute_existing.lnh)."""
    lm = ln_rate_ho(mu, rho, g, drift, seff)
    if lm < -20:
        return lm
    return ln_hazard(mu, rho, g, drift, seff, N=N, ql=ql, top=top)


# 2. grid order of the principal eigenvalue (eigenvalue route only)
say("2. principal eigenvalue against the grid size N_q (beta = 10); error relative to the Richardson value")
g, drift, seff, tb = model(10)
for rho, mu in ((1e5, 0.0015), (1e5, 0.004), (1e4, 0.020), (1e3, 0.10)):
    Ns = [250, 500, 1000, 2000, 4000, 8000, 16000]
    v = np.array([ln_hazard(mu, rho, g, drift, seff, N=n) for n in Ns])
    ref = v[-1] + (v[-1] - v[-2]) / 3.0
    err = np.abs(v - ref)
    orders = np.log2(err[:-2] / err[1:-1])
    say(f"   rho {rho:.0e} mu {mu}: ln r = {ref:.6f}; |error| " + " ".join(f"{e:.1e}" for e in err[:-1])
        + "; observed orders " + " ".join(f"{o:.2f}" for o in orders))
say()

# ------------------------------------------------------------------------------------------------------------------
# 3 and 4: sensitivities and numerical budget at every point
K10 = 0.362
ams = []
for f in ("../../stochastic/splitting/results/valid/ams_summary.csv", "../../stochastic/splitting/results/tail/ams_summary.csv"):
    d = np.genfromtxt(f, delimiter=",", names=True, dtype=None, encoding=None)
    for r in d:
        ams.append((10, float(r["rho"]), float(r["mu"]), float(r["rate"]), float(r["se"])))

server_tb = np.loadtxt("../../analysis/cost/results/s0branch_b10_timed.txt", usecols=(1, 2, 3, 4, 5))
server_tb = server_tb[np.argsort(server_tb[:, 0])]

FOLD_ERR = 2e-5


def analyse(B, rho, mu, M, Ms):
    g, drift, seff, tb = M
    base = lnr(mu, rho, g, drift, seff)
    e = 1e-3
    dmu = 1e-3 * mu
    s_mu = (lnr(mu + dmu, rho, g, drift, seff) - lnr(mu - dmu, rho, g, drift, seff)) / (2 * dmu)
    s_S = (lnr(mu, rho, g, drift, lambda y: seff(y) * (1 + e)) - lnr(mu, rho, g, drift, lambda y: seff(y) * (1 - e))) / (2 * e)
    s_g = (lnr(mu, rho, g * (1 + e), drift, seff) - lnr(mu, rho, g * (1 - e), drift, seff)) / (2 * e)
    s_k = (lnr(mu, rho, g, lambda y: drift(y) * (1 + e), seff) - lnr(mu, rho, g, lambda y: drift(y) * (1 - e), seff)) / (2 * e)
    # numerical budget
    e_fold = abs(s_mu) * FOLD_ERR
    tbh = tb[::2]                                            # every other section
    g2, d2, s2, _ = model(B, tbh)
    e_int = abs(lnr(mu, rho, g2, d2, s2) - base) / 3.0       # linear interpolation, O(h^2)
    if base < -20:
        e_grid = 0.0                                        # quadrature route: checked separately
        e_bd = 0.0
    else:
        e_grid = abs(lnr(mu, rho, g, drift, seff, N=8000) - base)
        e_bd = max(abs(lnr(mu, rho, g, drift, seff, ql=-0.7) - base), abs(lnr(mu, rho, g, drift, seff, top=0.45) - base))
    e_plat = abs(lnr(mu, rho, *Ms[:3]) - base) if Ms is not None else np.nan
    return base, s_mu, s_S, s_g, s_k, e_fold, e_int, e_grid, e_bd, e_plat


say("3-4. sensitivities d ln r / d(.) (mu; relative S, g, drift) and numerical error budget |d ln r|")
rows = []
for B in (9, 10, 11, 12):
    M = model(B)
    Ms = model(10, server_tb) if B == 10 else None
    for rho, mu, n, E in points(B):
        rows.append((0, B, rho, mu, n, E) + analyse(B, rho, mu, M, Ms))
M10 = model(10)
Ms10 = model(10, server_tb)
for B, rho, mu, rate, se in ams:
    rows.append((1, B, rho, mu, rate, se) + analyse(B, rho, mu, M10, Ms10))
R = np.array(rows, dtype=float)
# columns: 0 kind, 1 B, 2 rho, 3 mu, 4 n|rate, 5 E|se, 6 lnr, 7 s_mu, 8 s_S, 9 s_g, 10 s_k, 11 fold, 12 int, 13 grid,
#          14 bd, 15 plat
np.savetxt("audit/theory_checks_points.txt", R, fmt="%.6g",
           header="kind(0 direct,1 AMS) beta rho mu n|rate E|se lnr s_mu s_S s_g s_drift e_fold e_interp e_grid "
                  "e_bound e_platform")
num = R[:, 11] + R[:, 12] + R[:, 13] + R[:, 14]
numP = num + np.nan_to_num(R[:, 15])
X = K10 * R[:, 2] * R[:, 3] ** 1.5
for kind, lab in ((0, "direct ensembles"), (1, "AMS points")):
    for grp, m in (("near (rho>=1e4)", R[:, 2] >= 1e4), ("far (rho<=4e3)", R[:, 2] < 1e4)):
        k = (R[:, 0] == kind) & m
        if not k.any():
            continue
        say(f"   {lab}, {grp}: {k.sum()} points")
        say(f"     s_mu: {R[k, 7].min():.0f} .. {R[k, 7].max():.0f}; s_S: {R[k, 8].min():.2f} .. {R[k, 8].max():.2f}; "
            f"s_g: {R[k, 9].min():.2f} .. {R[k, 9].max():.2f}; s_drift: {R[k, 10].min():.2f} .. {R[k, 10].max():.2f}")
        say(f"     numerical |d ln r| (fold+interp+grid+bounds): median {np.median(num[k]):.4f}, max {num[k].max():.4f}; "
            f"parts max: fold {R[k, 11].max():.4f}, interp {R[k, 12].max():.4f}, grid {R[k, 13].max():.5f}, "
            f"bounds {R[k, 14].max():.5f}; platform (beta 10) max {np.nanmax(R[k, 15]) if np.isfinite(R[k, 15]).any() else float('nan'):.4f}")
say()
say("   Kramers check at the example point beta 10, rho 1e5, mu 0.0015 (X = K rho mu^1.5):")
g, drift, seff, tb = M10
row = analyse(10, 1e5, 0.0015, M10, Ms10)
Xe = K10 * 1e5 * 0.0015 ** 1.5
say(f"     full predictor: s_mu {row[1]:.0f}, s_S {row[2]:.3f}, s_g {row[3]:.3f}, s_drift {row[4]:.3f}")
say(f"     Kramers:        s_mu {-(1.5 * K10 * 1e5 * 0.0015 ** 0.5 - 1 / (2 * 0.0015)):.0f}, s_S {Xe:.3f}, "
    f"s_g {1 - Xe:.3f}, s_kappa {(1 + Xe) / 2:.3f}")
say()
say("   AMS points: observed ln(rate/pred) +- 1.96 se/rate against the numerical budget")
for r, nb, nbp in zip(R[R[:, 0] == 1], num[R[:, 0] == 1], numP[R[:, 0] == 1]):
    obs = np.log(r[4]) - r[6]
    say(f"     rho {r[2]:.0e} mu {r[3]:.5f}: ln R {obs:+.3f} +- {1.96 * r[5] / r[4]:.3f}; numerical {nb:.4f} "
        f"(with platform {nbp:.4f}); s_mu {r[7]:.0f}, s_S {r[8]:.2f}")
say()

# direct ensembles pooled: observed pooled ln ratio against exposure-weighted numerical budget
say("   direct ensembles pooled by beta and group: ln(pooled ratio) against the largest numerical budget")
for B in (9, 10, 11, 12):
    for grp, m in (("near", R[:, 2] >= 1e4), ("far", R[:, 2] < 1e4)):
        k = (R[:, 0] == 0) & (R[:, 1] == B) & m
        if not k.any():
            continue
        pooled = R[k, 4].sum() / (np.exp(R[k, 6]) * R[k, 5]).sum()
        ci = 1.96 / np.sqrt(R[k, 4].sum())
        say(f"     beta {B} {grp}: ln ratio {np.log(pooled):+.3f} +- {ci:.3f}; numerical budget max {num[k].max():.4f}, "
            f"median {np.median(num[k]):.4f}")
say()

# ------------------------------------------------------------------------------------------------------------------
# 5. time-step expansion of the simulator's fold (beta 10) and the step needed with the continued fold
dts = np.array([0.005, 0.0025, 0.00125])
af = np.array([14.086803, 14.083237, 14.081450])
d1, d2 = af[0] - af[1], af[1] - af[2]
c1 = np.polyfit(dts, af, 1)[0]
p2 = np.polyfit(dts, af, 2)
R1, R2 = 2 * af[1] - af[0], 2 * af[2] - af[1]
say("5. fold of the simulator against dt (beta 10)")
say(f"   differences {d1:.6f}, {d2:.6f}, ratio {d1 / d2:.3f}; linear slope c1 = {c1:.4f}; quadratic fit {p2}")
say(f"   Richardson (first order) {R1:.6f}, {R2:.6f}; second level {(4 * R2 - R1) / 3:.6f}; "
    f"continued fold 14.07940; residual {(4 * R2 - R1) / 3 - 14.0794:.2e}")
for rho, mu in ((1e5, 0.0015), (1e5, 0.006), (1e4, 0.020), (1e3, 0.10)):
    s = analyse(10, rho, mu, M10, None)[1]
    g, drift, seff, _ = M10
    exact = lnr(mu, rho, g, drift, seff) - lnr(mu + af[0] - 14.0794, rho, g, drift, seff)
    X = 0.362 * rho * mu**1.5
    say(f"   rho {rho:.0e} mu {mu} (X {X:.2f}): s_mu {s:.0f}; dt for a 10 % rate error with the continued fold "
        f"(c1 dt |s_mu| = 0.1): {0.1 / (abs(s) * c1):.2e}; rate factor from the dt = 0.005 shift alone: "
        f"exp({abs(s) * (af[0] - 14.0794):.1f}) linearised, exp({exact:.2f}) exact")
open("audit/theory_checks.txt", "w").write(__doc__ + "\n" + "\n".join(out) + "\n")
