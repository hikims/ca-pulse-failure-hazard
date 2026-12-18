"""Check of the first model's reference folds (2026-12-18): refit the fine noise-free scans (results/foldcheck_b<B>,
hscheme 2 and 1) with the start-aware bottleneck time t0 + (pi/2 + arctan(q0 sqrt(kappa/|mu|))) / (g sqrt(kappa |mu|)),
q0 = c(start profile) - c*, instead of t0 + pi / (g sqrt(kappa |mu|)), which assumes a start far above the bottleneck.
usage: python3 fold_startaware_check.py -> audit/fold_startaware_check.txt"""
import glob
import re

import numpy as np
from scipy.optimize import curve_fit

from frozen_compare import branch
from sq_mfpt import PAR

out = []
for B, p in PAR.items():
    br = np.genfromtxt(f"../../deterministic/continuation/results/beta{B}/branch_dx=0.05_L=300.csv", delimiter=",", names=True)
    o = np.argsort(br["c"])
    cb, ab = br["c"][o], br["alpha"][o]
    k = np.argmin(ab)
    cf = np.polyfit(cb[k - 10:k + 11], ab[k - 10:k + 11], 2)
    cstar = -cf[1] / (2 * cf[0])
    g, kap = p["g"], p["kap"]
    for hs in (2, 1):
        R = []
        for f in glob.glob(f"../../stochastic/spde/results/foldcheck_b{B}/hs{hs}_a*.log"):
            a = float(re.search(r"_a([0-9.]+)\.log", f).group(1))
            txt = open(f).read()
            m = re.search(r"failures=(\d+) exposure=([0-9.]+).*c0=([0-9.]+)", txt)
            if m:
                R.append((a, int(m.group(1)), float(m.group(2)), float(m.group(3))))
        if not R:
            continue
        R = np.array(sorted(R))
        fail = R[R[:, 1] == 2]
        ok = R[R[:, 1] == 0]
        a, t, q0 = fail[:, 0], fail[:, 2] / 2, fail[:, 3] - cstar
        plain = lambda x, t0, af: t0 + np.pi / (g * np.sqrt(kap * np.clip(af - x, 1e-12, None)))

        def aware(x, t0, af, q0=q0):
            m = np.clip(af - x, 1e-12, None)
            return t0 + (np.pi / 2 + np.arctan(q0 * np.sqrt(kap / m))) / (g * np.sqrt(kap * m))

        pp, _ = curve_fit(plain, a, t, p0=[-13, a.max() + 2e-5])
        pa, _ = curve_fit(aware, a, t, p0=[-13, a.max() + 2e-5])
        out.append(f"beta {B} hs {hs}: start q0 {q0.min():.4f}-{q0.max():.4f}; last fail {a.max():.5f}, first survive "
                   f"{ok[:, 0].min() if len(ok) else np.nan:.5f}; plain fit {pp[1]:.6f} (t0 {pp[0]:.1f}), start-aware "
                   f"{pa[1]:.6f} (t0 {pa[0]:.1f}); reference used {p['fold']:.6f}, aware - used {pa[1] - p['fold']:+.1e}")
print("\n".join(out))
open("audit/fold_startaware_check.txt", "w").write(__doc__ + "\n" + "\n".join(out) + "\n")
