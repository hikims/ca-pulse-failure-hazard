"""deterministic fold of the simulator (hscheme=2, dt=0.005) at another beta: results/detfold_b<B>/a*.log.
Fit failure time t0 + A/sqrt(af - alpha) with A = pi/(g sqrt kap) fixed (and free).
usage: python3 beta_fold.py B g kappa"""
import sys, glob, re, numpy as np
from scipy.optimize import curve_fit
B, g, kap = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
A0 = np.pi / (g * np.sqrt(kap))
R = []
for f in glob.glob(f'../../stochastic/spde/results/detfold_b{B}/*.log'):
    a = float(re.search(r'/a([0-9.]+)\.log', f).group(1))
    m = re.search(r'failures=(\d+) exposure=([0-9.]+)', open(f).read())
    if m:
        R.append((a, int(m.group(1)), float(m.group(2))))
R = np.array(sorted(R))
fail = R[R[:, 1] == 2]
ok = R[R[:, 1] == 0]
a, t = fail[:, 0], fail[:, 2] / 2
sel = a >= a.max() - 0.004
p, _ = curve_fit(lambda x, t0, af: t0 + A0 / np.sqrt(np.clip(af - x, 1e-9, None)), a[sel], t[sel],
                 p0=[-13, a.max() + 1e-4])
q, _ = curve_fit(lambda x, t0, af, A: t0 + A / np.sqrt(np.clip(af - x, 1e-9, None)), a[sel], t[sel],
                 p0=[-13, a.max() + 1e-4, A0])
print(f"beta={B}: last fail {a.max():.4f}, first survive {ok[:, 0].min() if len(ok) else np.nan:.4f}; "
      f"A fixed ({A0:.3f}) af={p[1]:.5f}; free af={q[1]:.5f} A={q[2]:.3f}")
