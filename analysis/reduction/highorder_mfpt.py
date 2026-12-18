"""beta = 10 failure rates against the normal form with higher-order terms from the Newton branch and linear theory:
drift F(q) = g (mu - [alpha_b(q) - alpha*]) with the exact branch alpha_b(c) (q = c - c*), g = 0.742 (highorder.py,
q in [-0.2, 0.05]; also = -lambda1 / alpha_b'), noise S(q) = zero-frequency S of the lead observable (highorder.py),
interpolated, constant outside the computed range.  Variants switch each term on/off; no fitted parameter."""
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.special import logsumexp
from sq_mfpt import PAR, load

QL = 0.5     # absorbing point -QL; was 0.3 until 2026-12-17 (as hazard.py)
d = np.genfromtxt('../../deterministic/continuation/results/beta10/branch_dx=0.05_L=300.csv', delimiter=',', names=True)
o = np.argsort(d['c'])
CS, AS, KAP = 1.2450, 14.07940, 2.0234
qb, dab = d['c'][o] - CS, d['alpha'][o] - AS
# exact fold of the branch (minimum of a local quadratic) so that dab(0) = 0
k = np.argmin(dab)
cf = np.polyfit(qb[k - 10:k + 11], dab[k - 10:k + 11], 2)
q_min = -cf[1] / (2 * cf[0])
qb = qb - q_min
dab = dab - np.polyval(cf, q_min)
QS = np.array([-0.198, -0.148, -0.098, -0.048, -0.018, 0.012, 0.022, 0.052])
SS = np.array([6.860, 5.927, 4.861, 4.271, 3.943, 3.604, 3.686, 3.356])
S_FOLD = np.interp(0.0, QS, SS)


def ln_rate_ho(mu, rho, g, drift, sfun):
    q0 = np.sqrt(max(mu, 0) / KAP)
    y = np.linspace(-QL, q0 + 0.25, 12000)
    h = y[1] - y[0]
    D = sfun(y) / (2 * rho)
    b = g * (mu - drift(y))
    # start at the stable zero of the drift (q > 0)
    pos = (y > 0) & (b < 0)
    qs = y[np.argmax(pos)] if pos.any() else q0
    psi = -cumulative_trapezoid(b / D, y, initial=0.0)
    inner = np.logaddexp.accumulate((-psi - np.log(D))[::-1])[::-1] + np.log(h)
    m = y <= qs
    return -(logsumexp(psi[m] + inner[m]) + np.log(h))


quad = lambda y: KAP * y**2
branch = lambda y: np.interp(y, qb, dab)
s_const = lambda y: np.full_like(y, S_FOLD)
s_q = lambda y: np.interp(y, QS, SS)
VAR = {'quadratic, S const (=4k)': (0.73, quad, lambda y: np.full_like(y, 3.686)),
       'quadratic, S(fold) const': (0.742, quad, s_const),
       'branch drift, S const': (0.742, branch, s_const),
       'quadratic, S(q)': (0.742, quad, s_q),
       'branch drift + S(q)': (0.742, branch, s_q)}

if __name__ == '__main__':
    print(f"fold of the Newton branch at q = {q_min:+.5f}; S at the fold {S_FOLD:.3f}")
    for qq in (-0.2, -0.1, 0.1, 0.2):
        print(f"  alpha_b - alpha* at q={qq:+.1f}: branch {branch(np.array([qq]))[0]:.5f}, kap q^2 {KAP*qq*qq:.5f}")
    p = PAR[10]
    D = load(p)
    rho, mu, nf, r = D.T
    lr = np.log(r)
    for name, (g, dr, sf) in VAR.items():
        th = np.array([ln_rate_ho(m, R, g, dr, sf) for m, R in zip(mu, rho)])
        res = lr - th
        within = []
        for R in sorted(set(rho)):
            kk = rho == R
            if kk.sum() >= 3:
                within.append(np.polyfit(mu[kk] * R**(2 / 3), res[kk], 1)[0])
        print(f"  {name:28s} mean ratio {np.exp(res.mean()):.2f}, rms(ln) {np.sqrt(np.mean(res**2)):.3f}, "
              f"slope vs ln rho {np.polyfit(np.log(rho), res, 1)[0]:+.3f}, mean within-rho slope vs rho^(2/3) mu {np.mean(within):+.3f}")
        if name == 'branch drift + S(q)':
            for R in sorted(set(rho)):
                kk = rho == R
                print(f"     rho={int(R):6d}: " + " ".join(f"{x:.2f}" for x in np.exp(res[kk][np.argsort(mu[kk])])))
