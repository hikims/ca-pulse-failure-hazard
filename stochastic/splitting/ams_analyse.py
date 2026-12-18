"""AMS results against direct simulation and the predictor (MATCOM revision, 2026-12-17).

For every <dir>/a<alpha>_rho<rho>_ams.csv (one line per independent AMS run):
  rate      mean over runs of r = nu * p, with its standard error (sd / sqrt(runs));
  log10p    mean and sd over runs (spread of a single run);
  cost      simulated time per run (paths + regeneration + collector), mean;
  direct    late failures n and exposure E of the direct ensemble at the same (alpha, rho), if any (beta 10 sets);
  pred      predicted rate (Algorithm 1, fixed rule), mu = alpha - simulator fold (14.08680).
With --pool, runs at the same (alpha, rho) in different dirs are pooled (independent seeds required). Where a direct
rate exists, also prints z = (ln AMS - ln direct) / sqrt(se_AMS^2 / AMS^2 + 1/n), the chi-square of z over the points
and the inverse-variance weighted mean of AMS/direct.
usage: python3 ams_analyse.py [--pool] <dir> [<dir> ...]  -> prints a table; writes ams_summary.csv in the first dir."""
import csv
import glob
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
T01 = os.path.join(HERE, "..", "analysis/reduction")
sys.path.insert(0, T01)
os.chdir(T01)  # the reduction helpers read their tables with relative paths

from frozen_compare import branch, tables  # noqa: E402
from recompute_existing import SETS, lnh, load  # noqa: E402

FOLD = SETS[10][2]  # simulator fold at beta 10, dt 0.005


def predictor():
    tb = tables(10)
    qb, dab = branch(10)
    g = float(np.interp(0.0, tb[:, 0], tb[:, 3]))
    drift = lambda y: np.interp(y, qb, dab)  # noqa: E731
    seff = lambda y: np.interp(y, tb[:, 0], tb[:, 4])  # noqa: E731
    s0 = float(np.interp(0.0, tb[:, 0], tb[:, 4]))
    const = lambda y: s0 + 0.0 * np.asarray(y)  # noqa: E731
    return (lambda mu, rho: float(np.exp(lnh(mu, rho, g, drift, seff))),
            lambda mu, rho: float(np.exp(lnh(mu, rho, g, drift, const))))


def direct_points():
    """(rho, mu) -> (n, E), summed over ensembles at the same point (beta 10 sets)."""
    out = {}
    for rho, mu, n, E in load(10, FOLD):
        key = (int(round(rho)), round(mu, 5))
        a, b = out.get(key, (0.0, 0.0))
        out[key] = (a + n, b + E)
    return out


def read_runs(f):
    R_all = list(csv.DictReader(open(f)))
    # runs with a timed-out path or an incomplete collector are not valid estimates (ams.cpp header)
    R = [r for r in R_all if int(r["timeouts"]) == 0 and int(r.get("incomplete", 0)) == 0]
    if len(R) < len(R_all):
        print(f"{os.path.basename(f)}: {len(R_all) - len(R)} incomplete runs excluded")
    return R


def main(dirs, pool=False):
    pred, pred_c = predictor()
    direct = direct_points()
    groups = {}  # (dir label, alpha, rho) -> runs
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(HERE, d, "*_ams.csv"))):
            alpha, rho = re.search(r"a([0-9.]+)_rho([0-9]+)_ams", f).groups()
            key = ("+".join(dirs) if pool else d, float(alpha), int(rho))
            groups.setdefault(key, []).extend(read_runs(f))
    rows = []
    for (d, alpha, rho), R in groups.items():
        rate = np.array([float(r["rate"]) for r in R])
        lp = np.array([float(r["log10p"]) for r in R])
        cost = np.array([float(r["T_paths"]) + float(r["T_regen"]) + float(r["T_collect"]) for r in R])
        nu = np.array([float(r["nu"]) for r in R])
        mu = alpha - FOLD
        n, E = direct.get((rho, round(mu, 5)), (0.0, 0.0))
        rows.append(dict(dir=d, alpha=alpha, rho=rho, mu=mu, runs=len(R), rate=rate.mean(),
                         se=rate.std(ddof=1) / np.sqrt(len(R)) if len(R) > 1 else np.nan,
                         lp_mean=lp.mean(), lp_sd=lp.std(ddof=1) if len(R) > 1 else np.nan,
                         nu=nu.mean(), cost=cost.mean(), n=n, E=E,
                         direct=n / E if E > 0 else np.nan, pred=pred(mu, rho), pred_c=pred_c(mu, rho),
                         timeouts=sum(int(r["timeouts"]) for r in R),
                         extinct=sum(int(r["extinct"]) for r in R)))
    print(f"{'rho':>7} {'mu':>8} {'runs':>4} {'AMS rate':>10} {'s.e.':>9} {'sd lg p':>7} {'direct':>10} {'n':>4} "
          f"{'pred':>10} {'AMS/pred':>8} {'dir/pred':>8} {'AMS/dir':>7} {'z':>5} {'cost/run':>9}")
    zs, lw = [], []
    for r in sorted(rows, key=lambda r: (r["dir"], -r["rho"], r["mu"])):
        z = np.nan
        if r["n"] > 0:
            v = (r["se"] / r["rate"]) ** 2 + 1.0 / r["n"]
            z = np.log(r["rate"] / r["direct"]) / np.sqrt(v)
            zs.append(z)
            lw.append((np.log(r["rate"] / r["direct"]), 1.0 / v))
        print(f"{r['rho']:7d} {r['mu']:8.5f} {r['runs']:4d} {r['rate']:10.3e} {r['se']:9.2e} {r['lp_sd']:7.2f} "
              f"{r['direct']:10.3e} {r['n']:4.0f} {r['pred']:10.3e} {r['rate'] / r['pred']:8.3f} "
              f"{r['direct'] / r['pred']:8.3f} {r['rate'] / r['direct']:7.3f} {z:5.2f} {r['cost']:9.0f}")
        if r["timeouts"] or r["extinct"]:
            print(f"        timeouts {r['timeouts']} extinct {r['extinct']}")
    if zs:
        x = np.array([a for a, _ in lw])
        w = np.array([b for _, b in lw])
        m = (w * x).sum() / w.sum()
        print(f"chi2 = {np.sum(np.square(zs)):.2f} on {len(zs)} points; weighted mean AMS/direct = {np.exp(m):.3f} "
              f"[{np.exp(m - 1.96 / np.sqrt(w.sum())):.3f}, {np.exp(m + 1.96 / np.sqrt(w.sum())):.3f}]")
    if rows:
        out = os.path.join(HERE, dirs[0], "ams_summary.csv")
        with open(out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--pool"]
    main(args or ["results/valid_mac"], pool="--pool" in sys.argv[1:])
