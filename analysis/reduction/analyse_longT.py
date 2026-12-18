"""overnight runs (2026-12-15): rare-event scan (results/longT, T=6000) + binscan2 (T=1000), and dt check (results/dtrate).
(1) all-theory 1-D normal form (K=0.345, delta=0.8) against every point, reference = the scheme's own fold;
(2) exponent test: ln r = c0 + c1 ln(rho) - B * rho * mu_eff^P with P free (mu_eff = alpha - fold - 0.8/rho);
(3) dt=0.0025 rates against theory with that dt's own fold 14.08324."""
import numpy as np, glob, re
from scipy.optimize import least_squares
g, kap = 0.73, 2.0234
src = open('compare.py').read()
exec(src[src.index('from scipy.special'):src.index('def pred')])
t0 = 50.0


def load(pattern, T):
    rows = []
    for f in glob.glob(pattern):
        a, rho = re.search(r'a([0-9.]+)_rho([0-9]+)_rep', f).groups()
        t = np.genfromtxt(f, delimiter=',', names=True)['tfail']
        cens = t < 0
        tt = np.where(cens, T, t)
        early = ((~cens) & (t < t0)).sum()
        at = tt >= t0
        late = ((~cens) & (t >= t0)).sum()
        expo = (tt[at] - t0).sum()
        rows.append((float(rho), float(a), early, late, late / expo if expo > 0 else np.nan, expo))
    return np.array(rows)


def report(D, fold, label):
    print(f"== {label}  (reference fold {fold})")
    for rho, a, early, late, r, expo in sorted(D.tolist()):
        th = np.exp(ln_rate_1d(a - fold - 0.8 / rho, rho, 0.345))
        print(f"  rho={rho:7.0f} a={a:.6f} mu={a-fold:.5f} failures={int(late):4d} (early {int(early)}) "
              f"rate={r:.3e} theory={th:.3e} ratio={r/th if late > 0 else float('nan'):.2f}")


fold = 14.08680
B2 = load('../../stochastic/spde/results/binscan2/*_rep.csv', 1000.0)
LT = load('../../stochastic/spde/results/longT/*_rep.csv', 6000.0)
report(LT, fold, 'long T = 6000')
D = np.vstack([B2, LT]) if len(LT) else B2
D = D[(D[:, 3] >= 3) & (D[:, 2] <= 19)]
lr = np.log(D[:, 4])
rho, mu = D[:, 0], D[:, 1] - fold - 0.8 / D[:, 0]
th = np.array([ln_rate_1d(m, r, 0.345) for m, r in zip(mu, rho)])
print(f"\nall-theory rms(ln r) over {len(D)} points: {np.sqrt(np.mean((th - lr)**2)):.3f}")
w = np.sqrt(D[:, 3])  # weight ~ sqrt(number of failures)
res = lambda p: w * (p[0] + p[1] * np.log(rho) - np.exp(p[2]) * rho * mu**p[3] - lr)
for P0 in (1.0, 1.5, 2.0):
    s = least_squares(res, [0, 0, np.log(1.0), P0])
    J = s.jac
    cov = np.linalg.pinv(J.T @ J) * (s.fun @ s.fun) / max(len(lr) - 4, 1)
    print(f"free exponent fit (start P={P0}): P = {s.x[3]:.3f} +- {np.sqrt(cov[3,3]):.3f}, "
          f"B = {np.exp(s.x[2]):.3f}, rms = {np.sqrt(np.mean((s.fun / w)**2)):.3f}")
for P in (1.0, 1.5, 2.0):
    s = least_squares(lambda p: res([p[0], p[1], p[2], P]), [0, 0, 0])
    print(f"  P fixed {P}: rms = {np.sqrt(np.mean((s.fun / w)**2)):.3f}")

DT = load('../../stochastic/spde/results/dtrate/*_rep.csv', 1000.0)
if len(DT):
    report(DT, 14.08324, 'dt = 0.0025 (own fold 14.08324)')
