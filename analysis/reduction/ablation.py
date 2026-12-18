"""Error budget of the predictor (MATCOM revision, 2026-12-17): pooled ratio of simulated to predicted rates when
one ingredient of Algorithm 1 is replaced, for the ensembles of the parity comparison (beta 9-12, fixed rule).
Pooled ratio of a group = sum of late failures / sum of (predicted rate * late exposure).
Groups: near the fold (rho >= 1e4) and farther from it (rho <= 4e3).
Variants:
  full       Algorithm 1 (principal eigenvalue, computed branch drift, S_eff(q), simulator fold)
  constS     S_eff(q) replaced by S_eff(0)
  quad       computed branch drift replaced by the quadratic kappa q^2
  kramers    principal eigenvalue replaced by Kramers' formula with g(0), kappa, S_eff(0) (quadratic drift)
  contfold   Algorithm 1 with the continued fold alpha* as reference instead of the simulator's fold
usage: python3 ablation.py  -> audit/ablation.txt"""
import glob

import numpy as np

from bias_check import load_all
from frozen_compare import branch, tables
from recompute_existing import SETS, lnh, load

KAPPA = {9: 1.960, 10: 2.023, 11: 2.088, 12: 2.148}           # Table 2
ALPHA_CONT = {9: 12.7893, 10: 14.0794, 11: 15.3606, 12: 16.6338}


def points(B):
    D = load(B, SETS[B][2])
    if B == 11:
        dirs = sorted(glob.glob("../../stochastic/spde/results/blind_b11_s*"))
        files = [d + "/*_rep.csv" for d in dirs]
        extra = load_all(dict(files=files, T=[1500.0] * len(files), fold=SETS[11][2], delta=0.0))
        D = np.vstack([D, extra])
    return D


rows = []
for B in (9, 10, 11, 12):
    tb = tables(B)
    qb, dab = branch(B)
    g = float(np.interp(0.0, tb[:, 0], tb[:, 3]))
    S0 = float(np.interp(0.0, tb[:, 0], tb[:, 4]))
    kap = KAPPA[B]
    K = 8 * g / (3 * S0 * np.sqrt(kap))
    drift = lambda y, qb=qb, dab=dab: np.interp(y, qb, dab)
    seff = lambda y, tb=tb: np.interp(y, tb[:, 0], tb[:, 4])
    const = lambda y, S0=S0: S0 + 0.0 * np.asarray(y)
    off = SETS[B][2] - ALPHA_CONT[B]
    for rho, mu, n, E in points(B):
        full = np.exp(lnh(mu, rho, g, drift, seff))
        cs = np.exp(lnh(mu, rho, g, drift, const))
        qd = np.exp(lnh(mu, rho, g, lambda y, k=kap: k * np.asarray(y) ** 2, seff))
        kr = g * np.sqrt(kap * mu) / np.pi * np.exp(-K * rho * mu ** 1.5)
        cf = np.exp(lnh(mu + off, rho, g, drift, seff))
        rows.append((B, rho, mu, n, E, full, cs, qd, kr, cf))
A = np.array(rows)
names = ["full", "constS", "quad", "kramers", "contfold"]
out = []
near = A[:, 1] >= 1e4
for gname, m in (("near (rho >= 1e4)", near), ("far (rho <= 4e3)", ~near)):
    out.append(f"{gname}: {m.sum()} ensembles, {A[m, 3].sum():.0f} late failures")
    for j, nm in enumerate(names):
        pooled = A[m, 3].sum() / (A[m, 5 + j] * A[m, 4]).sum()
        keep = m & (A[:, 3] >= 3)
        single = A[keep, 3] / A[keep, 4] / A[keep, 5 + j]
        out.append(f"  {nm:9s} pooled {pooled:10.4g}   single (n>=3) min {single.min():9.3g} median "
                   f"{np.median(single):9.3g} max {single.max():9.3g}")
    for B in (9, 10, 11, 12):
        mb = m & (A[:, 0] == B)
        if mb.sum() == 0:
            continue
        s = "  ".join(f"{nm} {A[mb, 3].sum() / (A[mb, 5 + j] * A[mb, 4]).sum():.3g}" for j, nm in enumerate(names))
        out.append(f"    beta {B}: {s}")
txt = "\n".join(out)
print(txt)
open("audit/ablation.txt", "w").write(__doc__ + "\n" + txt + "\n")

# LaTeX table body for the manuscript (paper/tables/tab_budget.tex); caption and label are in main.tex
LABELS = {"full": r"Algorithm~\ref{alg:pred}",
          "constS": r"$\Seff(q)$ replaced by $\Seff(0)$",
          "quad": r"computed branch $\Delta\alpha_b(q)$ replaced by $\kappa q^2$",
          "kramers": r"Kramers' formula \eqref{eq:kramers} ($\kappa q^2$, $g(0)$, $\Seff(0)$)",
          "contfold": r"continued fold $\alpha^*$ as reference instead of $\asim$"}


def fmt(x):
    return f"{x:.0f}" if x >= 100 else f"{x:.2f}"


lines = [r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l r r@{}}", r"\toprule",
         r"Predictor & {Near the fold} & {Farther from it} \\", r"\midrule"]
for j, nm in enumerate(names):
    vals = [A[m, 3].sum() / (A[m, 5 + j] * A[m, 4]).sum() for m in (near, ~near)]
    lines.append(f"{LABELS[nm]} & {fmt(vals[0])} & {fmt(vals[1])} \\\\")
lines += [r"\bottomrule", r"\end{tabular*}"]
open("../../paper/tables/tab_budget.tex", "w").write("\n".join(lines) + "\n")
