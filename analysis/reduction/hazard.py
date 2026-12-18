"""Principal decay rate (late-time hazard) of the 1-D Ito diffusion dq = b(q) dt + sqrt(2 D(q)) dW,
b = g (mu - drift(q)), D = S(q) / (2 rho), absorbing at q = QL (-0.5), reflecting at the top q = q_s + TOP.
Backward generator L f = b f' + D f'' = (1/pi) (pi D f')',  pi = exp(int b/D) / D  (stationary density).
Finite volumes on a uniform grid; the operator T = W^{-1} K (W = diag pi) is built in the log domain (not
symmetrised) and its eigenvalue nearest 0 is found by inverse iteration.  Checked: N 4000 -> 8000
changes rates by < 0.002 %, top 0.2-0.45 and absorbing point -0.25 to -0.4 negligible near the fold.
This is the quantity the SPDE measures after the t0 trim (exponential survival), unlike 1/MFPT from q_s."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from scipy.integrate import cumulative_trapezoid

QL = -0.5    # was -0.3 until 2026-12-17: too close to the slow pulse q_u = -0.28 of the farthest rho = 1e3
             # ensembles (predictor_audit.py); -0.4 and -0.5 give the same rates


def ln_hazard(mu, rho, g, drift, sfun, top=0.3, N=4000, ql=QL):
    q0 = np.sqrt(max(mu, 1e-12) / 2.0)
    y = np.linspace(ql, max(q0, 0.0) + top, N + 1)
    h = y[1] - y[0]
    D = sfun(y) / (2 * rho)
    b = g * (mu - drift(y))
    lnpi = cumulative_trapezoid(b / D, y, initial=0.0) - np.log(D)
    lnpi -= lnpi.max()
    ym = 0.5 * (y[1:] + y[:-1])
    lnpim = 0.5 * (lnpi[1:] + lnpi[:-1])                      # ln pi at midpoints (geometric mean)
    a = np.exp(lnpim) * sfun(ym) / (2 * rho)                  # pi D at midpoints
    # unknowns f_1..f_N (f_0 = 0 absorbing); Neumann at N via a_{N+1/2} = 0
    n = N
    diag = np.zeros(n); off = np.zeros(n - 1)
    for k in range(n):
        i = k + 1
        aL = a[i - 1]
        aR = a[i] if i < N else 0.0
        diag[k] = -(aL + aR) / h**2
        if k < n - 1:
            off[k] = a[i] / h**2
    # operator T = W^{-1} K (W = diag pi) built in the log domain: entries pi_{i+-1/2} D / (pi_i h^2)
    lp = lnpi[1:]
    D_m = sfun(ym) / (2 * rho)
    up = np.zeros(n - 1); lo = np.zeros(n - 1); dg = np.zeros(n)
    for k in range(n):
        i = k + 1
        cL = np.exp(lnpim[i - 1] - lp[k]) * D_m[i - 1] / h**2
        cR = np.exp(lnpim[i] - lp[k]) * D_m[i] / h**2 if i < N else 0.0
        dg[k] = -(cL + cR)
        if k < n - 1:
            up[k] = cR
        if k > 0:
            lo[k - 1] = cL
    T = sp.diags([lo, dg, up], [-1, 0, 1], format='csc')
    lu = sla.splu(T)
    x = np.ones(n)
    lam_old = 0.0
    for it in range(200):                                  # inverse iteration for the eigenvalue nearest 0
        z = lu.solve(x)
        lam = (x @ x) / (x @ z)
        x = z / np.linalg.norm(z)
        if it > 3 and abs(lam - lam_old) < 1e-10 * abs(lam):
            break
        lam_old = lam
    return np.log(-lam)


if __name__ == '__main__':
    from normal_form import ln_rate
    g, kap = 0.73, 2.0234
    quad = lambda y: kap * y**2
    for mu, rho in ((0.05, 1e3), (0.02, 1e4), (0.0013, 1e5), (0.005, 1e5)):
        S = 3.84
        lh = ln_hazard(mu, rho, g, quad, lambda y: np.full_like(y, S))
        lm = ln_rate(mu, rho, 8 * g / (3 * S * np.sqrt(kap)), g, kap)
        lh2 = ln_hazard(mu, rho, g, quad, lambda y: np.full_like(y, S), N=8000)
        print(f"mu={mu} rho={rho:g}: hazard {np.exp(lh):.4e} (N 8000: {np.exp(lh2):.4e}), 1/MFPT {np.exp(lm):.4e}, ratio {np.exp(lh-lm):.4f}")
