"""beta = 10: white 1-D normal form with the observable-free (translation-normalised) S(q) of s0_fold.py.
Pooled SPDE / model failure counts per rho (all points with early <= 19, Poisson), no fitted parameter."""
import numpy as np
from sq_mfpt import PAR
from bias_check import load_all
from highorder_mfpt import ln_rate_ho, branch, quad

d = np.array([[float(x) for x in (l.split()[0][2:], l.split()[7])] for l in open('s0q_b10.log')])
QS, SS = d[:, 0], d[:, 1]
S_FOLD = np.interp(0.0, QS, SS)
p = PAR[10]
rho, mu, n, E = load_all(p).T
VAR = {f'S const = S_fold {S_FOLD:.3f}': (0.742, quad, lambda y: np.full_like(y, S_FOLD)),
       'S(q), quadratic drift': (0.742, quad, lambda y: np.interp(y, QS, SS)),
       'S(q), branch drift': (0.742, branch, lambda y: np.interp(y, QS, SS))}
print(f"S at the fold {S_FOLD:.3f}")
for name, (g, dr, sf) in VAR.items():
    lam = np.array([np.exp(ln_rate_ho(m, R, g, dr, sf)) for m, R in zip(mu, rho)]) * E
    tot = n.sum() / lam.sum()
    per = " ".join(f"{int(R)}:{n[rho == R].sum() / lam[rho == R].sum():.2f}" for R in np.unique(rho))
    ok = n >= 3
    lr = np.log(n[ok] / lam[ok])
    print(f"  {name:32s} total {tot:.3f} | per rho {per} | rms(ln) n>=3 {np.sqrt(np.mean(lr**2)):.3f}")
