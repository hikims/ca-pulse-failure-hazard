"""q-dependent noise in the 1-D normal form: dq = g(mu - kap q^2) dt + sqrt(S0 s(q)/rho) dW (Ito).
Exact MFPT from q0 = +sqrt(mu/kap) to the absorbing point -QL, reflecting at +inf:
    tau = int_{-QL}^{q0} dy e^{psi(y)} int_y^inf dz e^{-psi(z)} / D(z),  psi' = -b/D,  D = S0 s(q) / (2 rho).
s(q) from the measured speed variance at beta = 10 (varqbin/varqbx: S_meas(q0) = 4.19 (1 - 4.10 q0), q0 = 0.027-0.122).
Variants for s(q): const; linear (1 - s q) on both sides (clipped at 0.2); linear for q > 0 and const for q < 0;
exponential exp(-s q). Compared with the failure rates at beta = 9, 10, 12 (t0 = 50 trimmed rates)."""
import glob, re, numpy as np
from scipy.optimize import least_squares
from scipy.special import logsumexp
from scipy.integrate import cumulative_trapezoid
from normal_form import ln_rate, QL

SREL = 4.10


def ln_rate_var(mu, rho, K, g, kap, sfun):
    S0 = 8 * g / (3 * K * np.sqrt(kap))
    q0 = np.sqrt(max(mu, 0) / kap)
    Dq0 = S0 / (2 * rho)
    y = np.linspace(-QL, q0 + 12 * np.sqrt(Dq0 / (g * kap * max(q0, 1e-3))) + 0.2, 8000)
    h = y[1] - y[0]
    D = S0 * sfun(y) / (2 * rho)
    b = g * (mu - kap * y**2)
    psi = -cumulative_trapezoid(b / D, y, initial=0.0)
    inner = np.logaddexp.accumulate((-psi - np.log(D))[::-1])[::-1] + np.log(h)
    m = y <= q0
    return -(logsumexp(psi[m] + inner[m]) + np.log(h))


VARIANTS = {
    'const': lambda q: np.ones_like(q),
    'linear both sides': lambda q: np.clip(1 - SREL * q, 0.2, None),
    'linear q>0, const q<0': lambda q: np.where(q > 0, np.clip(1 - SREL * q, 0.2, None), 1.0),
    'exponential': lambda q: np.exp(-6.19 * q),
}

PAR = {9: dict(g=0.73455, kap=1.9601, K=0.3917, fold=12.79553, delta=0.0,
               files=['../../stochastic/spde/results/betascan_b9/*_rep.csv'], T=[1000.0]),
       10: dict(g=0.73, kap=2.0234, K=0.345, fold=14.08680, delta=0.8,
                files=['../../stochastic/spde/results/binscan2/*_rep.csv', '../../stochastic/spde/results/longT/*_rep.csv'],
                T=[1000.0, 6000.0]),
       12: dict(g=0.69968, kap=2.1480, K=0.2652, fold=16.64373, delta=0.0,
                files=['../../stochastic/spde/results/betascan_b12/*_rep.csv'], T=[1000.0])}
T0 = 50.0


def load(p):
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
            if late >= 3 and early <= 19:
                rows.append((float(rho), float(a) - p['fold'] - p['delta'] / float(rho), late, late / expo))
    return np.array(rows)


if __name__ == '__main__':
    q = np.array([-0.05, 0.0, 0.05])
    print("check const variant = ln_rate:", ln_rate_var(0.005, 1e4, 0.345, 0.73, 2.0234, VARIANTS['const']),
          ln_rate(0.005, 1e4, 0.345, 0.73, 2.0234))
    for B, p in PAR.items():
        D = load(p)
        rho, mu, nf, r = D.T
        lr, w = np.log(r), np.sqrt(nf)
        print(f"\nbeta={B}: {len(D)} points, K_th={p['K']}")
        for name, sf in VARIANTS.items():
            th = np.array([ln_rate_var(m, R, p['K'], p['g'], p['kap'], sf) for m, R in zip(mu, rho)])
            f = least_squares(lambda x: (np.array([ln_rate_var(m, R, x[0], p['g'], p['kap'], sf)
                                                    for m, R in zip(mu, rho)]) - lr) * w, [p['K']],
                              bounds=([0.05], [3]))
            res = lr - th
            sl = np.polyfit(th, res, 1)[0]
            print(f"  {name:24s} all-theory rms {np.sqrt(np.mean(res**2)):.3f}, mean ratio {np.exp(res.mean()):.2f}, "
                  f"slope vs ln r_th {sl:+.3f} | K fit {f.x[0]:.3f} = {f.x[0]/p['K']:.3f} K_th, "
                  f"wrms {np.sqrt(np.mean((f.fun/w)**2)):.3f}")
