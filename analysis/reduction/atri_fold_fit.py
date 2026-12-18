"""Second model (Atri et al. 1993): fold of the simulator from the noise-free fine scans (stochastic/spde/run_atri_fine.sh),
as for the first model (Section "Reference fold"), with g, kappa at the fold (s0branch_atri.txt, Newton branch) fixed.
The runs start from the Newton profile at c = 1.0605, only q0 = 0.0063 above the fold speed, so the passage through the
bottleneck of q' = g (mu - kappa q^2), mu < 0, from q0 takes (pi/2 + arctan(q0 sqrt(kappa/|mu|))) / (g sqrt(kappa |mu|))
rather than the full pi / (g sqrt(kappa |mu|)); the fit uses this start-aware form (t0 and alpha_sim free), and also
the plain form t0 + A / sqrt(alpha_sim - alpha) with A = pi/(g sqrt(kappa)) and with A free, for comparison.
The largest failing and the smallest surviving alpha bracket the fold. Also the time-step expansion of the fold.
usage: python3 atri_fold_fit.py -> audit/atri_fold_fit.txt"""
import glob
import re

import numpy as np
from scipy.optimize import curve_fit

tb = np.loadtxt("s0branch_atri.txt", usecols=(1, 2, 3, 4, 5))
tb = tb[np.argsort(tb[:, 0])]
G0 = float(np.interp(0.0, tb[:, 0], tb[:, 3]))
br = np.genfromtxt("../../deterministic/continuation/results/atri/branch_dx=0.05_L=300.csv", delimiter=",", names=True)
o = np.argsort(br["c"])
cb, ab = br["c"][o], br["alpha"][o]
k = np.argmin(ab)
cf = np.polyfit(cb[k - 10:k + 11], ab[k - 10:k + 11], 2)
KAPPA = cf[0]
ALPHA_NEWTON = np.polyval(cf, -cf[1] / (2 * cf[0]))
A_FIX = np.pi / (G0 * np.sqrt(KAPPA))
CSTAR = -cf[1] / (2 * cf[0])
Q0 = 1.0605 - CSTAR

out = [f"g(0) {G0:.4f}, kappa {KAPPA:.4f}, Newton fold {ALPHA_NEWTON:.6f}, A = pi/(g sqrt(kappa)) = {A_FIX:.4f}"]
folds = {}
for dt in ("0.005", "0.0025", "0.00125"):
    al, tf, surv = [], [], []
    for f in sorted(glob.glob(f"../../stochastic/spde/results/atri_fine_dt{dt}/a*_rep.csv")):
        a = float(re.search(r"/a([0-9.]+)_rho", f).group(1))
        d = np.genfromtxt(f, delimiter=",", names=True)
        if np.all(d["tfail"] >= 0):
            al.append(a)
            tf.append(d["tfail"].mean())
        else:
            surv.append(a)
    al, tf = np.array(al), np.array(tf)
    amax = al.max()
    amin_surv = min(surv)

    def aware(a, t0, af):
        m = np.maximum(af - a, 1e-12)
        return t0 + (np.pi / 2 + np.arctan(Q0 * np.sqrt(KAPPA / m))) / (G0 * np.sqrt(KAPPA * m))

    pa, cova = curve_fit(aware, al, tf, p0=[0.0, amax + 2e-5])
    res = tf - aware(al, *pa)

    def aware_free(a, t0, af, G):                        # G = g sqrt(kappa) free (kappa kept in the arctan term)
        m = np.maximum(af - a, 1e-12)
        return t0 + (np.pi / 2 + np.arctan(Q0 * np.sqrt(KAPPA / m))) / (G * np.sqrt(m))

    pf, covf = curve_fit(aware_free, al, tf, p0=[pa[0], pa[1], G0 * np.sqrt(KAPPA)], maxfev=20000)
    free_txt = (f"; start-aware with g sqrt(kappa) free: {pf[2]:.4f} +- {np.sqrt(covf[2, 2]):.4f} "
                f"(theory {G0 * np.sqrt(KAPPA):.4f}), fold {pf[1]:.6f}")
    fix = lambda a, t0, af: t0 + A_FIX / np.sqrt(af - a)
    p, cov = curve_fit(fix, al, tf, p0=[0.0, amax + 2e-5])
    free = lambda a, t0, af, A: t0 + A / np.sqrt(af - a)
    near = al >= amax - 0.0004
    q, covq = curve_fit(free, al[near], tf[near], p0=[p[0], p[1], A_FIX], maxfev=20000)
    folds[float(dt)] = pa[1]
    out.append(f"dt {dt}: failing up to {amax:.5f}, surviving from {amin_surv:.5f}; start-aware fit: fold {pa[1]:.6f} "
               f"+- {np.sqrt(cova[1, 1]):.1e}, t0 {pa[0]:.1f}, rms residual {np.sqrt(np.mean(res**2)):.2f}; "
               f"plain, A fixed: fold {p[1]:.6f} (t0 {p[0]:.1f}); plain, A free: fold {q[1]:.6f}, A {q[2]:.3f}" + free_txt)
dts = np.array(sorted(folds))
af = np.array([folds[d] for d in dts])
c1 = np.polyfit(dts, af, 1)
out.append(f"fold against dt: slope c1 = {c1[0]:.4f}, extrapolation to dt -> 0 {c1[1]:.6f}; Newton {ALPHA_NEWTON:.6f}; "
           f"difference {c1[1] - ALPHA_NEWTON:+.1e}")
out.append(f"differences {af[2] - af[1]:+.2e} (dt 0.005 -> 0.0025), {af[1] - af[0]:+.2e} (0.0025 -> 0.00125)")
print("\n".join(out))
open("audit/atri_fold_fit.txt", "w").write(__doc__ + "\n" + "\n".join(out) + "\n")
