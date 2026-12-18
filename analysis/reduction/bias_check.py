"""selection bias check: the weighted log-rate fits use only points with >= 3 late failures, which biases
low-count points upward.  Here: Poisson likelihood on the raw counts (late failures n, exposure E) of ALL points
(no lower count cut), model rate = f^-1 * r_th(mu + d_alpha).  Compare with the filtered fit."""
import glob, re
import numpy as np
from scipy.optimize import minimize
from sq_mfpt import PAR, T0
from normal_form import ln_rate

S0 = {9: 3.206, 10: 3.686, 12: 4.288}


def load_all(p):
    rows = []
    for pat, T in zip(p['files'], p['T']):
        for f in glob.glob(pat):
            a, rho = re.search(r'a([0-9.]+)_rho([0-9]+)_rep', f).groups()
            t = np.genfromtxt(f, delimiter=',', names=True)['tfail']
            cens = t < 0
            tt = np.where(cens, T, t)
            early = ((~cens) & (t < T0)).sum()
            late = ((~cens) & (t >= T0)).sum()
            expo = (tt[tt >= T0] - T0).sum()
            if early <= 19 and expo > 0:
                rows.append((float(rho), float(a) - p['fold'] - p['delta'] / float(rho), late, expo))
    return np.array(rows)



if __name__ == '__main__':
    for B, p in PAR.items():
        K0 = 8 * p['g'] / (3 * S0[B] * np.sqrt(p['kap']))
        D = load_all(p)
        rho, mu, n, E = D.T

        def nll(x, cut):
            lf, da = x[0], x[1] * 1e-4
            lr = np.array([ln_rate(m + da, R, K0, p['g'], p['kap']) for m, R in zip(mu, rho)]) - lf
            lam = np.exp(lr) * E
            s = n >= cut
            return -(n[s] * np.log(lam[s]) - lam[s]).sum()

        print(f"\nbeta={B}: {len(D)} points (n>=3: {(n>=3).sum()}), total failures {n.sum():.0f}")
        for cut in (0, 3):
            for name, x0, fix in (('f only', [0, 0], 1), ('d_alpha only', [0, 0], 0), ('f and d_alpha', [0, 0], None)):
                if fix is None:
                    s = minimize(lambda x: nll(x, cut), x0, method='Nelder-Mead')
                    x = s.x
                elif fix == 1:
                    s = minimize(lambda y: nll([y[0], 0], cut), [0], method='Nelder-Mead'); x = [s.x[0], 0]
                else:
                    s = minimize(lambda y: nll([0, y[0]], cut), [0], method='Nelder-Mead'); x = [0, s.x[0]]
                print(f"  cut n>={cut}  {name:14s} f={np.exp(-x[0]):.3f}  d_alpha={x[1]*1e-4:+.2e}  nll={s.fun:.2f}")
        # observed / expected counts by bins of expected count (no fit)
        lam = np.array([np.exp(ln_rate(m, R, K0, p['g'], p['kap'])) for m, R in zip(mu, rho)]) * E
        for lo, hi in ((0, 3), (3, 10), (10, 30), (30, 1e9)):
            s = (lam >= lo) & (lam < hi)
            if s.any():
                print(f"    expected {lo:>3}-{hi:<5g}: {s.sum():2d} pts, observed/expected = {n[s].sum()/lam[s].sum():.3f}")
