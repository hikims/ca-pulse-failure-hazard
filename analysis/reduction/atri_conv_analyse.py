"""Second model, POST-HOC time-step check (after the fixed-rule analysis): two points, rho 2e3 (mu 0.00799) and
rho 1e4 (mu 0.00242), at dt = 0.005 (seeds 1-3; seed 1 = the test ensemble) and dt = 0.0025 (seeds 2-3), each with mu
measured from its own simulator fold (4.542082 and 4.542151). Late failures after t0 = 50 s, T = 1500 s.
Output: rate per configuration, ratio dt 0.0025 / dt 0.005 with a 95 % profile interval (conditional binomial), and
the ratio to the fixed prediction.  usage: python3 atri_conv_analyse.py -> audit/atri_conv.txt"""
import glob

import numpy as np
from scipy.optimize import brentq

from atri_predict import ln_rate

T0, T = 50.0, 1500.0
R = "../../stochastic/spde/results/"


def late(files):
    n = E = 0.0
    for f in files:
        t = np.genfromtxt(f, delimiter=",", names=True)["tfail"]
        cens = t < 0
        tt = np.where(cens, T, t)
        n += ((~cens) & (t >= T0)).sum()
        E += (np.clip(tt, T0, T) - T0).sum()
    return n, E


def ratio_ci(n1, e1, n2, e2):
    """Ratio of two Poisson rates (2 over 1), profile-likelihood 95 % interval."""
    def ll(x):  # profile log-likelihood of theta = r2 / r1
        r1 = (n1 + n2) / (e1 + x * e2)
        return n1 * np.log(r1 * e1) - r1 * e1 + n2 * np.log(x * r1 * e2) - x * r1 * e2
    f = (n2 / e2) / (n1 / e1)
    lo = brentq(lambda x: ll(f) - ll(x) - 1.92, f / 10, f)
    hi = brentq(lambda x: ll(f) - ll(x) - 1.92, f, f * 10)
    return f, lo, hi


out = [__doc__]
for rho, mu, a1, a2 in ((2000, 0.00799, "4.550072", "4.550141"), (10000, 0.00242, "4.544502", "4.544571")):
    f1 = glob.glob(R + f"atri/a{a1}_rho{rho}_rep.csv") + glob.glob(R + f"atri_conv/a{a1}_rho{rho}_dt0.005_s*_rep.csv")
    f2 = glob.glob(R + f"atri_conv/a{a2}_rho{rho}_dt0.0025_s*_rep.csv")
    n1, e1 = late(f1)
    n2, e2 = late(f2)
    rp = np.exp(ln_rate(mu, rho))
    f, lo, hi = ratio_ci(n1, e1, n2, e2)
    out.append(f"rho {rho} mu {mu}: dt 0.005 ({len(f1)} ensembles) n {n1:.0f} r {n1 / e1:.3e} (ratio to prediction "
               f"{n1 / e1 / rp:.3f}); dt 0.0025 ({len(f2)} ensembles) n {n2:.0f} r {n2 / e2:.3e} (ratio "
               f"{n2 / e2 / rp:.3f}); rate ratio dt 0.0025 / 0.005 = {f:.3f} [{lo:.3f}, {hi:.3f}]")
print("\n".join(out[1:]))
open("audit/atri_conv.txt", "w").write("\n".join(out) + "\n")
