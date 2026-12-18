"""beta = 11 blind test against the predictions frozen in records/BLIND_B11_PREDICTIONS.txt (no change of model or rule).
Near points: pooled SPDE / predicted (S_eff rule) with 95 % interval; success criterion as written in the file.
Far points: where the measured rate sits relative to the bracket [S_eff rule, S = S_eff(0) const]."""
import numpy as np
from scipy.stats import chi2
from bias_check import load_all

AF = 15.369185
pred = {}
for l in open('../../records/BLIND_B11_PREDICTIONS.txt'):
    if l.startswith('#') or not l.strip():
        continue
    rho, mu, a, h, hc, kind = l.split()
    pred[(int(rho), round(float(mu), 6))] = (float(h), float(hc), kind)
p = dict(files=['../../stochastic/spde/results/blind_b11/*_rep.csv'], T=[1500.0], fold=AF, delta=0.0)
D = load_all(p)
near_n = near_e = 0.0
for rho, mu, n, E in D[np.lexsort((D[:, 1], D[:, 0]))]:
    key = (int(rho), round(mu, 6))
    h, hc, kind = pred[key]
    r = n / E
    lo, hi = chi2.ppf(0.025, 2 * n) / 2 / E, chi2.ppf(0.975, 2 * n + 2) / 2 / E
    print(f"{kind:4s} rho={rho:7.0f} mu={mu:.6f} n={n:4.0f} rate={r:.3e} [{lo:.2e}-{hi:.2e}] pred={h:.3e} "
          f"ratio={r / h:.3f}" + (f"  bracket const-S {hc:.3e} -> {'inside' if min(h, hc) <= r <= max(h, hc) else 'outside'}" if kind == 'far' else ''))
    if kind == 'near':
        near_n += n; near_e += h * E
if near_e > 0:
    lo, hi = chi2.ppf(0.025, 2 * near_n) / 2 / near_e, chi2.ppf(0.975, 2 * near_n + 2) / 2 / near_e
    ratio = near_n / near_e
    ok = 0.90 <= ratio <= 1.10 and (lo <= 1 <= hi or min(abs(lo - 1), abs(hi - 1)) <= 0.05)
    print(f"NEAR pooled: n={near_n:.0f}, SPDE/predicted {ratio:.3f} [{lo:.2f}-{hi:.2f}] -> criterion {'MET' if ok else 'NOT MET'}")
