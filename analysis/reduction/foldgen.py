"""own fold from results/foldgen_NAME (run_foldgen.sh): fit t_fail = t0 + A/sqrt(af - alpha) with A = pi/(g sqrt kap)
for hscheme 2 and 1.  usage: python3 foldgen.py NAME g kap"""
import glob, re, sys, numpy as np
from scipy.optimize import curve_fit

name, g, kap = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
A0 = np.pi / (g * np.sqrt(kap))
for hs in (2, 1):
    R = []
    for f in glob.glob(f'../../stochastic/spde/results/foldgen_{name}/hs{hs}_a*.log'):
        a = float(re.search(r'_a([0-9.]+)\.log', f).group(1))
        m = re.search(r'failures=(\d+) exposure=([0-9.]+)', open(f).read())
        if m:
            R.append((a, int(m.group(1)), float(m.group(2))))
    R = np.array(sorted(R))
    fail, ok = R[R[:, 1] == 2], R[R[:, 1] == 0]
    if len(ok) == 0 or len(fail) == 0:
        print(f"{name} hs={hs}: fold outside the window (fails {len(fail)}, survives {len(ok)})")
        continue
    a, t = fail[:, 0], fail[:, 2] / 2
    pr, _ = curve_fit(lambda x, t0, af: t0 + A0 / np.sqrt(np.clip(af - x, 1e-12, None)), a, t, p0=[-13, a.max() + 2e-5])
    print(f"{name} hs={hs}: last fail {a.max():.5f}, first survive {ok[:, 0].min():.5f}, fit af={pr[1]:.6f}")
