"""beta = 9, 12 failure rates (results_betascan.log) against the all-theory normal form (own fold, delta = 0);
K-only fit; free-exponent fit ln r = c0 + c1 ln rho - B rho mu^P."""
import re, numpy as np
from scipy.optimize import least_squares
from normal_form import ln_rate
from beta_plan import BETAS
rows = []
for ln in open('../../stochastic/spde/results_betascan.log'):
    m = re.search(r'beta=(\d+) mu=([0-9.]+) rpred=([0-9.e-]+) .*rho=(\d+) nrep=\d+ failures=(\d+) exposure=([0-9.]+)', ln)
    if m:
        rows.append([float(x) for x in m.groups()])
R = np.array(rows)
for B, p in BETAS.items():
    D = R[(R[:, 0] == B) & (R[:, 4] >= 3)]
    mu, rho, nf, ex = D[:, 1], D[:, 3], D[:, 4], D[:, 5]
    lr = np.log(nf / ex)
    w = np.sqrt(nf)
    th = np.array([ln_rate(m, r, p['K'], p['g'], p['kap']) for m, r in zip(mu, rho)])
    print(f"\nbeta={B}: {len(D)} points, K_th={p['K']:.3f}")
    for r in sorted(set(rho)):
        k = rho == r
        print(f"  rho={int(r):6d} measured/theory: " + " ".join(f"{x:.2f}" for x in np.exp(lr[k] - th[k])))
    print(f"  all-theory rms(ln r) = {np.sqrt(np.mean((lr - th)**2)):.3f}, mean ratio {np.exp(np.mean(lr - th)):.2f}")
    f = least_squares(lambda q: (np.array([ln_rate(m, r, q[0], p['g'], p['kap']) for m, r in zip(mu, rho)]) - lr) * w,
                      [p['K']], bounds=([0.01], [5]))
    print(f"  K-only fit: K={f.x[0]:.3f} (K/K_th={f.x[0]/p['K']:.3f}), wrms {np.sqrt(np.mean((f.fun/w)**2)):.3f}")
    def res(q, P=None):
        PP = q[3] if P is None else P
        return q[0] + q[1] * np.log(rho) - q[2] * rho * mu**PP - lr
    f = least_squares(res, [0, 0.5, 1, 1.5])
    J = f.jac
    cov = np.linalg.inv(J.T @ J) * np.sum(f.fun**2) / (len(lr) - 4)
    print(f"  free exponent: P={f.x[3]:.3f} +- {np.sqrt(cov[3, 3]):.3f}, rms {np.sqrt(np.mean(f.fun**2)):.3f}")
    for PP in (1.0, 1.5, 2.0):
        g = least_squares(lambda q: res(q, PP), [0, 0.5, 1])
        print(f"    P={PP}: rms {np.sqrt(np.mean(g.fun**2)):.3f}")
