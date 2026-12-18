"""beta = 9, 10, 12: white normal form (quadratic drift, kappa and g per beta) with the observable-free
(translation-normalised) S(q) of s0_fold.py on each beta's own branch (s0q_b{B}.log).  No fitted parameter.
Pooled SPDE / model failure counts per rho (all points with early <= 19, Poisson)."""
import numpy as np
from sq_mfpt import PAR
from bias_check import load_all
from highorder_mfpt import ln_rate_ho

G = {9: 0.73455, 10: 0.742, 12: 0.69968}
FLOOR = {9: 0.20, 10: 0.26, 12: 0.18}
for B, p in PAR.items():
    d = np.array([[float(l.split()[0][2:]), float(l.split()[7])] for l in open(f's0q_b{B}.log')])
    QS, SS = d[:, 0], d[:, 1]
    sf = lambda y, q=QS, s=SS: np.interp(y, q, s)
    drift = lambda y, k=p['kap']: k * y**2
    rho, mu, n, E = load_all(p).T
    lam = np.array([np.exp(ln_rate_ho(m, R, G[B], drift, sf)) for m, R in zip(mu, rho)]) * E
    per = " ".join(f"{int(R)}:{n[rho == R].sum() / lam[rho == R].sum():.2f}" for R in np.unique(rho))
    ok = n >= 3
    lr = np.log(n[ok] / lam[ok])
    print(f"beta={B}: S(fold) = {np.interp(0.0, QS, SS):.3f}; total {n.sum() / lam.sum():.3f} | per rho {per} | "
          f"rms(ln) {np.sqrt(np.mean(lr**2)):.3f} (Poisson floor {FLOOR[B]})")

# variant: exact Newton-branch drift alpha_b(q) - alpha* instead of kappa q^2 (fold of the branch at q = 0)
print("\nwith the branch drift:")
for B, p in PAR.items():
    br = np.genfromtxt(f'../../deterministic/continuation/results/beta{B}/branch_dx=0.05_L=300.csv', delimiter=',', names=True)
    o = np.argsort(br['c'])
    cb, ab = br['c'][o], br['alpha'][o]
    k = np.argmin(ab)
    cf = np.polyfit(cb[k - 10:k + 11], ab[k - 10:k + 11], 2)
    cmin = -cf[1] / (2 * cf[0])
    qb, dab = cb - cmin, ab - np.polyval(cf, cmin)
    d = np.array([[float(l.split()[0][2:]), float(l.split()[7])] for l in open(f's0q_b{B}.log')])
    sf = lambda y, q=d[:, 0], s=d[:, 1]: np.interp(y, q, s)
    drift = lambda y, q=qb, a=dab: np.interp(y, q, a)
    rho, mu, n, E = load_all(p).T
    lam = np.array([np.exp(ln_rate_ho(m, R, G[B], drift, sf)) for m, R in zip(mu, rho)]) * E
    per = " ".join(f"{int(R)}:{n[rho == R].sum() / lam[rho == R].sum():.2f}" for R in np.unique(rho))
    ok = n >= 3
    lr = np.log(n[ok] / lam[ok])
    print(f"beta={B}: branch c_fold={cmin:.4f}; total {n.sum() / lam.sum():.3f} | per rho {per} | rms(ln) {np.sqrt(np.mean(lr**2)):.3f}")
