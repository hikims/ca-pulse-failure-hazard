"""Independent prediction test at beta = 11 (step 3 of the numerical check plan).  Everything is fixed BEFORE any
beta = 11 failure data exist: the rule of frozen_compare.py (g at the fold from s0branch_b11.txt, Newton-branch drift,
S_eff(q) over the whole branch, delta = 0, principal-eigenvalue hazard), the data rule (t0 = 50, keep points with
<= 19 failures before t0, pooled ratio = sum n / sum hazard * exposure), seed = 4, nrep = 192, Tmax = 1500.
Near-fold points (the quantitative claim): rho = 1e4, 3e4, 1e5 at predicted rates 1.5e-3, 4e-4, 1e-4.
Far-side points (bracket only): rho = 3e3 at 1e-3 and 2e-4; the prediction is the range between the S_eff rule
and S = S_eff(0) constant.
usage: python3 blind_plan.py OWN_FOLD   -> ../../stochastic/spde/blind_b11_jobs.txt and ../../records/BLIND_B11_PREDICTIONS.txt"""
import sys, datetime, numpy as np
from scipy.optimize import brentq
from frozen_compare import tables, branch
from hazard import ln_hazard as _lnh
from highorder_mfpt import ln_rate_ho


def ln_hazard(m, R, g, d, s):
    # as frozen_compare.py: for ln rate < -20 the inverse iteration loses precision; there hazard = 1/MFPT
    lm = ln_rate_ho(m, R, g, d, s)
    return lm if lm < -20 else _lnh(m, R, g, d, s)

B = 11
AF = float(sys.argv[1])
tb = tables(B); qb, dab = branch(B)
g0 = np.interp(0.0, tb[:, 0], tb[:, 3])
sf = lambda y: np.interp(y, tb[:, 0], tb[:, 4]); dr = lambda y: np.interp(y, qb, dab)
s0 = np.interp(0.0, tb[:, 0], tb[:, 4])
sc = lambda y: np.full_like(y, s0)
CS = 1.2737
rows = []
for rho, rates, kind in ((1e4, (1.5e-3, 4e-4, 1e-4), 'near'), (3e4, (1.5e-3, 4e-4, 1e-4), 'near'),
                         (1e5, (1.5e-3, 4e-4, 1e-4), 'near'), (3e3, (1e-3, 2e-4), 'far')):
    for r in rates:
        mu = brentq(lambda m: ln_hazard(m, rho, g0, dr, sf) - np.log(r), 1e-6, 0.06)
        mu = round(mu, 6)
        h = np.exp(ln_hazard(mu, rho, g0, dr, sf))
        hc = np.exp(ln_hazard(mu, rho, g0, dr, sc))
        rows.append((rho, mu, AF + mu, h, hc, kind))
with open('../../stochastic/spde/blind_b11_jobs.txt', 'w') as f:
    for rho, mu, a, h, hc, kind in rows:
        f.write(f"{B} {CS} {int(rho)} {a:.6f} {mu:.6f} {h:.4e}\n")
with open('../../records/BLIND_B11_PREDICTIONS.txt', 'w') as f:
    f.write(f"# beta = 11 blind predictions, written {datetime.datetime.now():%Y-%m-%d %H:%M} before any beta-11 SPDE run\n")
    f.write(f"# own fold (simulator, hscheme 2, fine grid) = {AF:.6f}; g(fold) = {g0:.4f}; S_eff(0) = {s0:.4f}; kappa(branch fit) in frozen_compare.branch\n")
    f.write("# rule: frozen_compare.py fixed rule; data rule: t0 = 50, early <= 19, pooled ratio; seed 4, nrep 192, Tmax 1500\n")
    f.write("# success criterion (near): pooled SPDE/model over near points within [0.90, 1.10] and 95% interval containing 1 or within 0.05 of it\n")
    f.write("# far points: SPDE rate expected between the two columns (S_eff rule, S = S_eff(0) const)\n")
    f.write("# rho mu alpha hazard_Seff hazard_Sconst kind\n")
    for rho, mu, a, h, hc, kind in rows:
        f.write(f"{int(rho)} {mu:.6f} {a:.6f} {h:.4e} {hc:.4e} {kind}\n")
print(open('../../records/BLIND_B11_PREDICTIONS.txt').read())
