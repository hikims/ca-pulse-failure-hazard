"""Second independent prediction test: beta = 10 with a slower gating variable, epsH = 1500 instead of 1000 (MATCOM
revision, 2026-12-17).  The first test changed beta, i.e. the release kinetics along the same family; this one changes
the time scale of the inhibitory gate H, which moves the fold (alpha* 14.079 -> 13.607), the fold speed (c* 1.245 ->
1.119), the coefficients g (0.742 -> 0.571), kappa (2.023 -> 2.309) and S_eff(0) (3.84 -> 2.17).
(A first choice, the IP3 diffusion constant D_P = 0.5, was dropped: P is nearly uniform at the fold, and the fold
moved by less than 1e-7, so the test would have repeated the reference case.)

Everything below is fixed BEFORE any epsH = 1500 failure run:
  predictor = the adopted rule (predictor_audit.py, 'adopted'): g = g(0) of s0branch_eps1500.txt, drift = the
              epsH = 1500 Newton branch alpha_b(q) - alpha*, noise S_eff(q) of s0branch_eps1500.txt (q from -0.5 to
              +0.67, constant beyond), no fold shift, principal-eigenvalue hazard with absorbing point q = -0.5;
  fold      = the simulator's own fold for epsH = 1500 (fold_fits.py, foldgen_eps1500 hs2, A fixed);
  data rule = t0 = 50, keep ensembles with <= 19 failures before t0, pooled ratio = sum of late failures / sum of
              predicted hazard x late exposure (recompute_existing.py conventions), nrep 192, Tmax 1500, hscheme 1;
  seeds     = 901, 902 for each near point, 921, 922 for each far point.
Near-fold points (the quantitative test): rho = 1e4, 3e4, 1e5 at predicted rates 1.5e-3 and 4e-4.
Far-side points: rho = 3e3 at predicted rates 1e-3 and 2e-4.
usage: python3 blind_eps_plan.py FOLD   -> ../../stochastic/spde/blind_eps1500_jobs.txt, ../../records/BLIND_EPS1500_PREDICTIONS.txt"""
import datetime
import sys

import numpy as np
from scipy.optimize import brentq

from predictor_audit import ln_rate, model

AF = float(sys.argv[1])
TABLE = "s0branch_eps1500.txt"
BRANCH = "../../deterministic/continuation/results/eps1500/branch_dx=0.05_L=300.csv"
PROFDIR = "../../deterministic/continuation/results/eps1500/prof"
CS = 1.1193
m = model(10, table=TABLE, branch_csv=BRANCH)
g0, drift, sfun, _ = m
tb = np.loadtxt(TABLE, usecols=(1, 5))
s0 = np.interp(0.0, *tb[np.argsort(tb[:, 0])].T)
m_const = (g0, drift, (lambda y: np.full_like(np.asarray(y, float), s0)), None)

rows = []
for rho, rates, kind, seeds in ((1e4, (1.5e-3, 4e-4), "near", (901, 902)), (3e4, (1.5e-3, 4e-4), "near", (901, 902)),
                                (1e5, (1.5e-3, 4e-4), "near", (901, 902)), (3e3, (1e-3, 2e-4), "far", (921, 922))):
    for r in rates:
        mu = brentq(lambda x: ln_rate(x, rho, m, ql=-0.5) - np.log(r), 1e-6, 0.1)
        mu = round(mu, 6)
        h = np.exp(ln_rate(mu, rho, m, ql=-0.5))
        hc = np.exp(ln_rate(mu, rho, m_const, ql=-0.5))
        rows.append((rho, mu, AF + mu, h, hc, kind, seeds))

with open("../../stochastic/spde/blind_eps1500_jobs.txt", "w") as f:
    for rho, mu, a, h, hc, kind, seeds in rows:
        for s in seeds:
            f.write(f"blind_eps1500 {PROFDIR} {CS} {a:.6f} {int(rho)} 10 {s} epsH=1500\n")
with open("../../records/BLIND_EPS1500_PREDICTIONS.txt", "w") as f:
    f.write(f"# beta = 10, epsH = 1500 blind predictions, written {datetime.datetime.now():%Y-%m-%d %H:%M} before any "
            "epsH = 1500 failure run\n")
    f.write(f"# own fold (simulator, hscheme 2, fine grid) = {AF:.6f}; Newton fold 13.606827, c* = {CS}; g(0) = {g0:.4f};"
            f" S_eff(0) = {s0:.4f}; kappa (branch fit) = 2.309\n")
    f.write("# rule: adopted predictor (s0branch_eps1500.txt, absorbing point -0.5); data rule: t0 = 50, early <= 19, "
            "pooled ratio; nrep 192, Tmax 1500, hscheme 1; seeds in ../stochastic/spde/blind_eps1500_jobs.txt\n")
    f.write("# success criterion (near): pooled SPDE/model over the six near points within [0.90, 1.10] and its 95% "
            "interval containing 1 or within 0.05 of it\n")
    f.write("# far points (expectation, not a pass criterion): from beta 9-12 the far-side SPDE rate exceeds the "
            "S_eff rule by about 25-40 %, so SPDE/model in [1.1, 1.5]; the S = S_eff(0) column is given for reference\n")
    f.write("# rho mu alpha hazard_Seff hazard_Sconst kind\n")
    for rho, mu, a, h, hc, kind, seeds in rows:
        f.write(f"{int(rho)} {mu:.6f} {a:.6f} {h:.4e} {hc:.4e} {kind}\n")
print(open("../../records/BLIND_EPS1500_PREDICTIONS.txt").read())
print(open("../../stochastic/spde/blind_eps1500_jobs.txt").read())
