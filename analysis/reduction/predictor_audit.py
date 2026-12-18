"""Predictor audit (MATCOM revision, 2026-12-17): how much do the predicted rates of the manuscript change with the
numerical choices of the one-dimensional eigenvalue problem and of the coefficient tables?

Ensembles: the same as make_numbers.py (recompute_existing.load with SETS, each beta at its simulator fold).
Base = the predictor of the first manuscript version: hazard.ln_hazard with N = 4000 cells, absorbing point -0.3,
upper end q_s + 0.3, tables s0branch_bB_v1.txt (q from -0.30 to +0.28, S_eff held constant beyond), g = g(0), drift =
Newton branch (dx 0.05).  The predictor adopted afterwards is the variant 'ext' (tables s0branch_bB.txt = the
extended tables audit/bB_ext.txt, absorbing point -0.5; the upper end stays at q_s + 0.3, see top0.45).
Part 1, variants of the first version (one change at a time):
  N8000                 8000 cells
  ql-0.4, ql-0.5        absorbing point
  top0.2, top0.45       upper end
  ext                   extended tables audit/bB_ext.txt (q from about -0.5 to +0.67), with ql -0.5 and top 0.45
  ext-rand2             as the adopted tables, other Arnoldi start vector (audit/bB_ext_rand2.txt), ql -0.5
  adopted               tables s0branch_bB.txt, ql -0.5
  fold+2e-5, fold-2e-5  simulator fold moved by 2e-5 (the agreement of the fold fits, Section 5.1)
Part 2, variants of the adopted predictor (tables s0branch_bB.txt, ql -0.5, top 0.3, N 4000):
  N8000, ql-0.4, ql-0.7, top0.2, top0.45, fold+-2e-5 as above;
  rand2                 other Arnoldi start vector (audit/bB_ext_rand2.txt)
  cut6                  six instead of three inflow-boundary cells left out of the noise sum (audit/bB_cut6.txt)
  dx0.025               beta 10 only: tables and branch from the dx = 0.025 Newton profiles (audit/b10_dx0.025.txt)
  first                 the first version (tables s0branch_bB_v1.txt, ql -0.3)
For each variant: the largest change of a predicted rate near the fold (rho >= 1e4) and on the far side
(rho <= 4e3), and the pooled simulated / predicted ratios on both sides per beta.  The unstable root q_u
(drift(q_u) = mu on the slow side) is checked to lie inside the absorbing point.
usage: python3 predictor_audit.py > audit/predictor_audit.txt"""
import numpy as np

from frozen_compare import branch, tables
from hazard import ln_hazard
from highorder_mfpt import ln_rate_ho
from recompute_existing import SETS, load, prof_ci


def model(B, table="s0branch_b{B}_v1.txt", branch_csv=None):
    table = table.format(B=B)
    tb = tables(B) if table is None else np.loadtxt(table, usecols=(1, 2, 3, 4, 5))[np.argsort(
        np.loadtxt(table, usecols=(1,)))]
    if branch_csv is None:
        qb, dab = branch(B)
    else:
        br = np.genfromtxt(branch_csv, delimiter=",", names=True)
        o = np.argsort(br["c"])
        cb, ab = br["c"][o], br["alpha"][o]
        k = np.argmin(ab)
        cf = np.polyfit(cb[k - 10:k + 11], ab[k - 10:k + 11], 2)
        CF = -cf[1] / (2 * cf[0])
        qb, dab = cb - CF, ab - np.polyval(cf, CF)
    g = np.interp(0.0, tb[:, 0], tb[:, 3])
    return g, (lambda y: np.interp(y, qb, dab)), (lambda y: np.interp(y, tb[:, 0], tb[:, 4])), (qb, dab)


def ln_rate(mu, rho, m, **kw):
    """Predicted ln r; default absorbing point -0.3 (first version) unless ql is given."""
    kw.setdefault("ql", -0.3)
    g, drift, sfun, _ = m
    lm = ln_rate_ho(mu, rho, g, drift, sfun)
    return lm if lm < -20 else ln_hazard(mu, rho, g, drift, sfun, **kw)


def q_unstable(mu, qb, dab):
    """Slow-side root of drift(q) = mu (the saddle, i.e. the slow pulse)."""
    k = qb < 0
    q, d = qb[k][::-1], dab[k][::-1]           # from the fold outward
    j = int(np.argmax(d >= mu))
    return np.interp(mu, d[j - 1:j + 1], q[j - 1:j + 1])


VARIANTS = [("N8000", {}, dict(N=8000)), ("ql-0.4", {}, dict(ql=-0.4)), ("ql-0.5", {}, dict(ql=-0.5)),
            ("top0.2", {}, dict(top=0.2)), ("top0.45", {}, dict(top=0.45)),
            ("ext", dict(table="audit/b{B}_ext.txt"), dict(ql=-0.5, top=0.45)),
            ("ext-rand2", dict(table="audit/b{B}_ext_rand2.txt"), dict(ql=-0.5)),
            ("adopted", dict(table="s0branch_b{B}.txt"), dict(ql=-0.5)),
            ("fold+2e-5", {}, dict(dmu=-2e-5)), ("fold-2e-5", {}, dict(dmu=+2e-5))]
ADOPTED = (dict(table="s0branch_b{B}.txt"), dict(ql=-0.5))
VARIANTS2 = [("N8000", {}, dict(N=8000)), ("ql-0.4", {}, dict(ql=-0.4)), ("ql-0.7", {}, dict(ql=-0.7)),
             ("top0.2", {}, dict(top=0.2)), ("top0.45", {}, dict(top=0.45)),
             ("rand2", dict(table="audit/b{B}_ext_rand2.txt"), {}),
             ("cut6", dict(table="audit/b{B}_cut6.txt"), {}),
             ("dx0.025", dict(table="audit/b10_dx0.025.txt",
                              branch_csv="../../deterministic/continuation/results/beta10/branch_dx=0.025_L=300.csv"), {}),
             ("first", dict(table="s0branch_b{B}_v1.txt"), dict(ql=-0.3)),
             ("fold+2e-5", {}, dict(dmu=-2e-5)), ("fold-2e-5", {}, dict(dmu=+2e-5))]


def fmt(n, e):
    f, lo, hi = prof_ci(n, e)
    return f"{f:.3f} [{lo:.3f}, {hi:.3f}]"


def run(B, D, base_m, base_kw, variants, label):
    rho, mu, n, E = D.T
    near, far = rho >= 1e4, rho <= 4e3
    base = np.array([ln_rate(x, R, base_m, **base_kw) for x, R in zip(mu, rho)])
    print(f"  {label:10s} near {fmt(n[near], np.exp(base[near]) * E[near])}"
          + (f"  far {fmt(n[far], np.exp(base[far]) * E[far])}" if far.any() else ""))
    for name, mkw, hkw in variants:
        if name == "dx0.025" and B != 10:
            continue
        m = model(B, **{k: v.format(B=B) for k, v in mkw.items()}) if mkw else base_m
        hkw = {**base_kw, **hkw}
        dmu = hkw.pop("dmu", 0.0)
        lr = np.array([ln_rate(x + dmu, R, m, **hkw) for x, R in zip(mu, rho)])
        d = np.expm1(lr - base) * 100
        big = lambda k: f"{d[k][np.argmax(np.abs(d[k]))]:+7.3f} %" if k.any() else "      -  "
        print(f"  {name:10s} near {fmt(n[near], np.exp(lr[near]) * E[near])}"
              + (f"  far {fmt(n[far], np.exp(lr[far]) * E[far])}" if far.any() else "")
              + f"  | largest rate change near {big(near)}, far {big(far)}", flush=True)


if __name__ == "__main__":
    total = 0
    for part, variants in ((1, VARIANTS), (2, VARIANTS2)):
        print(f"Part {part}: " + ("variants of the first version" if part == 1 else "variants of the adopted predictor"))
        for B in (9, 10, 11, 12):
            D = load(B, SETS[B][2])
            rho, mu, n, E = D.T
            if part == 1:
                total += len(D)
                m0, kw0 = model(B), {}
            else:
                m0, kw0 = model(B, table=ADOPTED[0]["table"]), dict(ADOPTED[1])
            qu = np.array([q_unstable(x, *m0[3]) for x in mu])
            print(f"beta {B}: {len(D)} ensembles, {int(n.sum())} late failures; unstable root q_u from {qu.min():.3f} "
                  f"to {qu.max():.3f}")
            run(B, D, m0, kw0, variants, "first" if part == 1 else "adopted")
    print(f"total ensembles: {total}")
