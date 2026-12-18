"""Simulator folds from all noise-free / rho = 1e9 fold scans (MATCOM manuscript, Sections 3.4 and 5.1).
For every scan the failure times below the fold are fitted by t_f = t0 + A / sqrt(alpha_sim - alpha), once with A
fixed at pi / (g sqrt(kappa)) (g, kappa of Table 2) and once with A free. hs2 = exponential (mean) update of H,
hs1 = binomial channels at rho = 1e9, hs0 = Euler update (the CLE scheme without noise).
usage: python3 fold_fits.py"""
import glob
import re

import numpy as np
from scipy.optimize import curve_fit

G_KAPPA = {9: (0.753, 1.960), 10: (0.742, 2.023), 11: (0.737, 2.088), 12: (0.721, 2.148),   # Table 2
           "eps1500": (0.571, 2.309)}   # beta 10 with epsH = 1500 (s0branch_eps1500.txt, branch fit; blind test 2)
SCANS = [("detfold (hs0, step 2e-4)", 10, "detfold/a*.log"), ("detfold2 (hs2, step 2e-4)", 10, "detfold2/a*.log"),
         ("detfold_b9 (hs2, step 5e-4)", 9, "detfold_b9/a*.log"), ("detfold_b12 (hs2, step 5e-4)", 12, "detfold_b12/a*.log")]
for B in (9, 10, 12):
    for hs in (2, 1):
        SCANS.append((f"foldcheck_b{B} hs{hs}", B, f"foldcheck_b{B}/hs{hs}_a*.log"))
for name, B in (("b10dt", 10), ("b10dt2", 10), ("b10dx", 10), ("b10L", 10), ("b11", 11), ("eps1500", "eps1500")):
    for hs in (2, 1):
        SCANS.append((f"foldgen_{name} hs{hs}", B, f"foldgen_{name}/hs{hs}_a*.log"))


def load(pattern):
    rows = []
    for f in glob.glob("../../stochastic/spde/results/" + pattern):
        a = float(re.search(r"a([0-9.]+)\.log", f).group(1))
        m = re.search(r"nrep=(\d+) failures=(\d+) exposure=([0-9.]+)", open(f).read())
        if m:
            rows.append((a, int(m.group(1)), int(m.group(2)), float(m.group(3))))
    return np.array(sorted(rows))


for label, B, pattern in SCANS:
    R = load(pattern)
    fail, ok = R[R[:, 2] == R[:, 1]], R[R[:, 2] == 0]
    a, t = fail[:, 0], fail[:, 3] / fail[:, 1]
    a = a[a >= a.max() - 0.004]
    t = t[-len(a):]
    g, kappa = G_KAPPA[B]
    A0 = np.pi / (g * np.sqrt(kappa))
    p, _ = curve_fit(lambda x, t0, af: t0 + A0 / np.sqrt(np.clip(af - x, 1e-12, None)), a, t, p0=[-13, a.max() + 2e-5])
    q, _ = curve_fit(lambda x, t0, A, af: t0 + A / np.sqrt(np.clip(af - x, 1e-12, None)), a, t,
                     p0=[-13, A0, a.max() + 2e-5], maxfev=20000)
    if not len(R) or not (R[:, 2] == 0).any():
        print(f"{label}: scan not finished")
        continue
    print(f"beta {B!s:>2s} {label:30s} {len(a):2d} failing alpha, last fail {a.max():.6f}, first survive "
          f"{ok[:, 0].min():.6f} | A fixed {A0:.3f}: fold {p[1]:.6f} | A free {q[1]:.3f}: fold {q[2]:.6f}")
