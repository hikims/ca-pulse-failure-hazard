"""Numbers quoted in the text of the MATCOM manuscript that are not in a table or a figure caption, recomputed from
the stored results.  python3 make_numbers.py  (about one minute).

1. near-fold (rho >= 1e4) and far-side (rho <= 4e3) ratios, simulated / predicted, per beta, for the fixed rule
   (S_eff(q) over the branch) and for the closure with S = S_eff(0) constant;
2. constant hazard: late failures in [50, 525) and [525, 1000)  (analysis/reduction/hazard_constancy.py);
3. pitfall 2: predicted rate at rho = 1e5 referenced to the Newton fold instead of the simulator's own fold;
4. asymptotic coefficient K = 8 g / (3 S_eff(0) sqrt(kappa)) per beta;
5. ghost passage coefficient pi / (g sqrt(kappa)) at beta = 10.
"""
import os
import subprocess
import sys

import numpy as np

PAPER = os.path.dirname(os.path.abspath(__file__))
T01 = os.path.join(PAPER, "..", "analysis", "reduction")
sys.path.insert(0, T01)
os.chdir(T01)

from frozen_compare import branch, tables  # noqa: E402
from make_figures import load, lnh, rate_model  # noqa: E402  (paper/make_figures.py, same rule as the figures)
from recompute_existing import SETS, prof_ci  # noqa: E402

sys.path.insert(0, PAPER)


def ratio(n, e):
    f, lo, hi = prof_ci(np.asarray(n, float), np.asarray(e, float))
    return f"{f:.3f} [{lo:.3f}, {hi:.3f}] (n = {int(np.sum(n))}, {len(n)} points)"


print("1. simulated / predicted by beta and side")
for B in (9, 10, 11, 12):
    g, drift, s_eff = rate_model(B)
    s0 = float(s_eff(np.array([0.0]))[0])
    D = load(B, SETS[B][2])
    rho, mu, n, E = D.T
    lam = np.array([np.exp(lnh(m, R, g, drift, s_eff)) for m, R in zip(mu, rho)]) * E
    lam0 = np.array([np.exp(lnh(m, R, g, drift, lambda y: np.full_like(y, s0))) for m, R in zip(mu, rho)]) * E
    for name, k in (("near rho >= 1e4", rho >= 1e4), ("far  rho <= 4e3", rho <= 4e3)):
        if k.sum() == 0:
            continue
        print(f"  beta {B} {name}: S_eff(q) {ratio(n[k], lam[k])}; S_eff(0) const {ratio(n[k], lam0[k])}; "
              f"mu {mu[k].min():.4f}-{mu[k].max():.4f}")

print("\n2. constant hazard")
print("  " + subprocess.run([sys.executable, "-W", "ignore", "hazard_constancy.py"], capture_output=True,
                            text=True).stdout.strip())

print("\n3. reference fold (beta = 10, rho = 1e5)")
g, drift, s_eff = rate_model(10)
a_newton, a_sim = 14.07940, 14.08680
for mu in (0.0010, 0.0015, 0.0030):
    r_sim = np.exp(lnh(mu, 1e5, g, drift, s_eff))
    r_new = np.exp(lnh(mu + (a_sim - a_newton), 1e5, g, drift, s_eff))
    print(f"  mu = {mu}: own fold r = {r_sim:.3e}; Newton fold r = {r_new:.3e}; ratio {r_sim / r_new:.2e} "
          f"(ln {np.log(r_sim / r_new):.1f})")
# Euler versus exponential channel update: folds 14.08734 and 14.08680 at dt = 0.005
for mu in (0.0015, 0.008):
    for R in (1e5, 1e4):
        r1 = np.exp(lnh(mu, R, g, drift, s_eff))
        r2 = np.exp(lnh(mu + (14.08734 - 14.08680), R, g, drift, s_eff))
        print(f"  fold offset 5.4e-4 at rho = {R:.0e}, mu = {mu}: rate factor {r1 / r2:.2f}")

print("\n4. K = 8 g / (3 S sqrt(kappa)) and 5. pi / (g sqrt(kappa))")
for B in (9, 10, 11, 12):
    tb = tables(B)
    br = np.genfromtxt(f"../../deterministic/continuation/results/beta{B}/branch_dx=0.05_L=300.csv", delimiter=",", names=True)
    o = np.argsort(br["c"])
    cb, ab = br["c"][o], br["alpha"][o]
    j = np.argmin(ab)
    kappa = np.polyfit(cb[j - 10:j + 11], ab[j - 10:j + 11], 2)[0]   # same 21-point fit as Table 2
    g0 = np.interp(0.0, tb[:, 0], tb[:, 3])
    s0 = np.interp(0.0, tb[:, 0], tb[:, 4])
    print(f"  beta {B}: kappa {kappa:.4f}, g {g0:.4f}, S_eff(0) {s0:.3f}, K = {8 * g0 / (3 * s0 * np.sqrt(kappa)):.4f}, "
          f"pi/(g sqrt kappa) = {np.pi / (g0 * np.sqrt(kappa)):.3f}")
