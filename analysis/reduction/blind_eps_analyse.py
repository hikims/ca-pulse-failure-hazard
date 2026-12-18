"""Second test with predictions fixed in advance (beta 10, epsH = 1500), analysed exactly as frozen in
records/BLIND_EPS1500_PREDICTIONS.txt (2026-12-17 17:00; blind_eps_plan.py): no change of model or rule.
Data rule: t0 = 50, ensembles with <= 19 failures before t0, the two seeds of a point pooled (sum of late failures and
late exposures).  Near points: pooled SPDE / predicted (S_eff rule) over the six points, exact Poisson 95 % interval,
success criterion as written in the file.  Far points: ratio and where the rate sits relative to [S_eff rule,
S = S_eff(0) const] (expectation [1.1, 1.5], not a criterion).
usage: python3 blind_eps_analyse.py  -> audit/blind_eps1500.txt"""
import glob
import re

import numpy as np
from scipy.stats import chi2

T0, TMAX, EARLY = 50.0, 1500.0, 19
pred = {}
for ln in open("../../records/BLIND_EPS1500_PREDICTIONS.txt"):
    if ln.startswith("#") or not ln.strip():
        continue
    rho, mu, a, h, hc, kind = ln.split()
    pred[(int(rho), a)] = (float(mu), float(h), float(hc), kind)

acc, kept, dropped = {}, 0, []
for f in sorted(glob.glob("../../stochastic/spde/results/blind_eps1500_s*/*_rep.csv")):
    a, rho = re.search(r"a([0-9.]+)_rho([0-9]+)_rep", f).groups()
    t = np.genfromtxt(f, delimiter=",", names=True)["tfail"]
    cens = t < 0
    tt = np.where(cens, TMAX, t)
    early = int(((~cens) & (t < T0)).sum())
    if early > EARLY:
        dropped.append((f, early))
        continue
    kept += 1
    n0, e0, k0 = acc.get((int(rho), a), (0, 0.0, 0))
    acc[(int(rho), a)] = (n0 + int(((~cens) & (t >= T0)).sum()), e0 + (tt[tt >= T0] - T0).sum(), k0 + 1)


def ci(n, e):
    return chi2.ppf(0.025, 2 * n) / 2 / e, chi2.ppf(0.975, 2 * n + 2) / 2 / e


lines = [f"{kept} ensembles kept, {len(dropped)} dropped by the early rule {dropped}"]
missing = [k for k in pred if k not in acc]
if missing:
    lines.append(f"MISSING points (runs not finished?): {missing}")
sums = {"near": [0, 0.0], "far": [0, 0.0]}
for (rho, a), (n, e, k) in sorted(acc.items(), key=lambda x: (pred[x[0]][3] == "far", x[0][0], x[0][1])):
    mu, h, hc, kind = pred[(rho, a)]
    r = n / e
    lo, hi = ci(n, e)
    txt = (f"{kind:4s} rho={rho:6d} mu={mu:.6f} ensembles={k} n={n:4d} rate={r:.3e} [{lo:.2e}, {hi:.2e}] "
           f"pred={h:.3e} ratio={r / h:.3f} [{lo / h:.3f}, {hi / h:.3f}]; const-S {hc:.3e} ratio {r / hc:.3f}")
    if kind == "far":
        txt += f" -> {'inside' if min(h, hc) <= r <= max(h, hc) else 'outside'} [S_eff rule, const S]"
    lines.append(txt)
    sums[kind][0] += n
    sums[kind][1] += h * e
for kind in ("near", "far"):
    n, ep = sums[kind]
    if ep == 0:
        continue
    lo, hi = ci(n, ep)
    ratio = n / ep
    txt = f"{kind.upper()} pooled: n={n}, SPDE/predicted {ratio:.3f} [{lo:.3f}, {hi:.3f}]"
    if kind == "near":
        ok = 0.90 <= ratio <= 1.10 and (lo <= 1 <= hi or min(abs(lo - 1), abs(hi - 1)) <= 0.05)
        txt += f" -> criterion {'MET' if ok else 'NOT MET'}"
    else:
        txt += f" -> {'inside' if 1.1 <= ratio <= 1.5 else 'outside'} the expected [1.1, 1.5]"
    lines.append(txt)
open("audit/blind_eps1500.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
