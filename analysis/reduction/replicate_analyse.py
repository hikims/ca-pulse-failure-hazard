"""Analysis of the replicate batches (stochastic/spde/run_batch.sh, extra_jobs.txt).
 Convergence (beta 10): for each configuration pool the first batch (results/conv_NAME, seed 3, if any) and the new batches
 (results/conv_NAME_s*), separately per rho; ratio to base with a 95 % interval on the log ratio
 (Poisson approximation, var = 1/n1 + 1/n2), and SPDE/model with a profile-likelihood interval.
 beta 11: frozen predictions; new seeds only, and new + original, at rho = 1e4 (mu 0.009190) and 1e5 (mu 0.001607)."""
import glob, numpy as np
from scipy.optimize import brentq
from bias_check import load_all
from frozen_compare import tables, branch
from hazard import ln_hazard

FOLDS = {'base': 14.086803, 'dt': 14.083237, 'dt2': 14.081450, 'dx': 14.086443, 'L': 14.086803,
         'far': 14.086803, 'far_dt2': 14.081450}
# dt2 = 0.00125 (foldgen_b10dt2, hs2 fine scan, fold_fits.py); far = rho 1e3 at mu = 0.048742 above the own fold,
# dt 0.005 (far) and 0.00125 (far_dt2), stochastic/spde/blind_far_jobs.txt (2026-12-17 evening)
REFERENCE = {'dt': 'base', 'dt2': 'base', 'dx': 'base', 'L': 'base', 'far_dt2': 'far'}


def prof_ci(N, E):
    f = N / E
    ll = lambda x: N * np.log(x) - x * E
    lo = brentq(lambda x: ll(f) - ll(x) - 1.92, 1e-9, f) if N > 0 else 0.0
    hi = brentq(lambda x: ll(f) - ll(x) - 1.92, f, 10 * f + 10)
    return f, lo, hi


def pooled(dirs, fold, T=1500.0):
    files = [d + '/*_rep.csv' for d in dirs]
    D = load_all(dict(files=files, T=[T] * len(files), fold=fold, delta=0.0))
    return D


if __name__ == '__main__':
    B = 10
    tb = tables(B); qb, dab = branch(B)
    g0 = np.interp(0.0, tb[:, 0], tb[:, 3])
    sf = lambda y: np.interp(y, tb[:, 0], tb[:, 4]); dr = lambda y: np.interp(y, qb, dab)
    R = '../../stochastic/spde/results/'
    res = {}
    print("CONVERGENCE (beta 10), all batches pooled per configuration")
    for name, fold in FOLDS.items():
        dirs = [d for d in [R + f'conv_{name}'] if glob.glob(d)] + sorted(glob.glob(R + f'conv_{name}_s*'))
        if not dirs:
            continue
        D = pooled(dirs, fold)
        for rho in (1e5, 1e4, 1e3):
            k = D[:, 0] == rho
            if not k.any():
                continue
            n, E, mu = D[k, 2].sum(), D[k, 3].sum(), D[k, 1][0]
            h = np.exp(ln_hazard(mu, rho, g0, dr, sf))
            f, lo, hi = prof_ci(n, h * E)
            res[(name, rho)] = (n, E)
            rel = ''
            if name in REFERENCE and (REFERENCE[name], rho) in res:
                nb, Eb = res[(REFERENCE[name], rho)]
                r = (n / E) / (nb / Eb); s = np.sqrt(1 / n + 1 / nb)
                rel = f" | rate/base {r:.3f} [{r * np.exp(-1.96 * s):.3f}-{r * np.exp(1.96 * s):.3f}]"
            print(f"  {name:7s} rho={rho:7.0f} batches={k.sum():d} n={n:5.0f} SPDE/model {f:.3f} [{lo:.3f}-{hi:.3f}]{rel}")

    print("\nBETA 11 replication against the frozen predictions")
    pred = {}
    for l in open('../../records/BLIND_B11_PREDICTIONS.txt'):
        if not l.startswith('#') and l.strip():
            rho, mu, a, h, hc, kind = l.split(); pred[(int(rho), round(float(mu), 6))] = float(h)
    AF = 15.369185
    for label, dirs in (('new seeds only', sorted(glob.glob(R + 'blind_b11_s*'))),
                        ('original seed 4 (same two points)', [R + 'blind_b11']),
                        ('new + original', [R + 'blind_b11'] + sorted(glob.glob(R + 'blind_b11_s*')))):
        if not dirs:
            continue
        D = pooled(dirs, AF)
        N = Ee = 0.0
        for rho in (1e4, 1e5):
            k = (D[:, 0] == rho) & np.isin(np.round(D[:, 1], 6), [0.009190, 0.001607])
            if not k.any():
                continue
            n = D[k, 2].sum(); E = D[k, 3].sum(); h = pred[(int(rho), round(D[k, 1][0], 6))]
            f, lo, hi = prof_ci(n, h * E)
            N += n; Ee += h * E
            print(f"  {label:34s} rho={rho:7.0f} batches={k.sum()} n={n:4.0f} SPDE/predicted {f:.3f} [{lo:.3f}-{hi:.3f}]")
        if Ee > 0:
            f, lo, hi = prof_ci(N, Ee)
            print(f"  {label:34s} both points pooled: n={N:.0f}, {f:.3f} [{lo:.3f}-{hi:.3f}]")
