"""Homogeneous rest states at the parameter values of the MATCOM manuscript (Section 2.1): for beta = 9-12 and alpha
at the simulator's own fold, all equilibria of the reaction terms with their stability (largest real part of the
3x3 Jacobian), and, for a few alpha, the smallest beta with a stable low-calcium rest state (bisection).
usage: python3 rest_check.py"""
from model import REF, rest_states

for B, a in ((9, 12.79553), (10, 14.08680), (11, 15.369185), (12, 16.64373)):
    p = dict(REF, beta=B, alpha=a)
    states = [f"C={C:.5f} H={H:.4f} max Re={max(ev.real):+.2e}" for C, P, H, ev in rest_states(p)]
    print(f"beta {B}, alpha {a}: {len(states)} equilibrium(s): " + " | ".join(states))


def low_stable(B, a):
    return any(C < 0.1 and max(ev.real) < 0 for C, P, H, ev in rest_states(dict(REF, beta=B, alpha=a)))


for a in (12.0, 14.0, 16.6, 20.0):
    lo, hi = 1.0, 20.0
    for _ in range(40):
        m = 0.5 * (lo + hi)
        if low_stable(m, a):
            hi = m
        else:
            lo = m
    print(f"alpha {a}: stable low rest state for beta >= {hi:.3f}")
