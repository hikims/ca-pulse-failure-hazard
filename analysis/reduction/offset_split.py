"""where does the remaining 10-20 % offset sit?  1-D white normal form with the linear-theory S(0) (tau_theory.py).
Fits (weights sqrt(n_f)):  (a) prefactor factor f only;  (b) K only;  (c) fold shift d_alpha only (mu -> mu + d_alpha);
(d) f and K;  (e) f and d_alpha.  Reports the fitted values with standard errors and the weighted rms."""
import numpy as np
from scipy.optimize import least_squares
from sq_mfpt import PAR, load
from normal_form import ln_rate

S0 = {9: 3.206, 10: 3.686, 12: 4.288}
for B, p in PAR.items():
    K0 = 8 * p['g'] / (3 * S0[B] * np.sqrt(p['kap']))
    D = load(p)
    rho, mu, nf, r = D.T
    lr = np.log(r)
    w = np.sqrt(nf)
    th = lambda K, da: np.array([ln_rate(m + da, R, K, p['g'], p['kap']) for m, R in zip(mu, rho)])
    fits = {'f only': (lambda x: (x[0] + th(K0, 0) - lr) * w, [0.0]),
            'K only': (lambda x: (th(x[0], 0) - lr) * w, [K0]),
            'd_alpha only': (lambda x: (th(K0, x[0] * 1e-4) - lr) * w, [0.0]),
            'f and K': (lambda x: (x[0] + th(x[1], 0) - lr) * w, [0.0, K0]),
            'f and d_alpha': (lambda x: (x[0] + th(K0, x[1] * 1e-4) - lr) * w, [0.0, 0.0])}
    print(f"\nbeta={B}: K(S0)={K0:.4f}, {len(D)} points; weighted rms with no fit "
          f"{np.sqrt(np.mean(((th(K0, 0) - lr) * w)**2) / np.mean(w**2)):.3f}")
    for name, (fun, x0) in fits.items():
        s = least_squares(fun, x0)
        J = s.jac
        dof = max(len(lr) - len(x0), 1)
        cov = np.linalg.pinv(J.T @ J) * (s.fun @ s.fun) / dof
        se = np.sqrt(np.diag(cov))
        txt = []
        for k, (v, e) in enumerate(zip(s.x, se)):
            if name.startswith('f') and k == 0:
                txt.append(f"f={np.exp(-v):.3f}±{np.exp(-v)*e:.3f}")
            elif 'K' in name and (k == 1 or name == 'K only'):
                txt.append(f"K/K0={v/K0:.3f}±{e/K0:.3f}")
            else:
                txt.append(f"d_alpha={v*1e-4:+.2e}±{e*1e-4:.1e}")
        chi = np.sqrt((s.fun @ s.fun) / np.sum(w**2))
        print(f"  {name:14s} " + ", ".join(txt) + f"   wrms {chi:.3f}")
