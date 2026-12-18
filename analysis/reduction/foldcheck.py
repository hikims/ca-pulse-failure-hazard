"""fine-grid fold of the simulator (results/foldcheck_b<B>, step 0.00005, Tmax 3000): hscheme=2 (mean update) and
hscheme=1 (binomial, rho = 1e9).  Fit failure time t0 + A/sqrt(af - alpha), A = pi/(g sqrt kap) fixed."""
import glob, re, numpy as np
from scipy.optimize import curve_fit
from sq_mfpt import PAR

for B, p in PAR.items():
    A0 = np.pi / (p['g'] * np.sqrt(p['kap']))
    for hs in (2, 1):
        R = []
        for f in glob.glob(f'../../stochastic/spde/results/foldcheck_b{B}/hs{hs}_a*.log'):
            a = float(re.search(r'_a([0-9.]+)\.log', f).group(1))
            m = re.search(r'failures=(\d+) exposure=([0-9.]+)', open(f).read())
            if m:
                R.append((a, int(m.group(1)), float(m.group(2))))
        if not R:
            continue
        R = np.array(sorted(R))
        fail = R[R[:, 1] == 2]
        ok = R[R[:, 1] == 0]
        part = R[R[:, 1] == 1]
        a, t = fail[:, 0], fail[:, 2] / 2
        pr, _ = curve_fit(lambda x, t0, af: t0 + A0 / np.sqrt(np.clip(af - x, 1e-12, None)), a, t,
                          p0=[-13, a.max() + 2e-5])
        print(f"beta={B} hs={hs}: last fail {a.max():.5f}, first survive {ok[:, 0].min() if len(ok) else np.nan:.5f}, "
              f"mixed {part[:, 0].tolist()}; fit af={pr[1]:.6f} (old reference {p['fold']:.5f}, "
              f"diff {pr[1]-p['fold']:+.2e})")
